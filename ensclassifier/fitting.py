"""Regimes, feature selection and fitting (ported from ensemble_calibration_with_features.ipynb).

Two regimes:
    agree     NB and NN name the same category; one logistic regression gives
              P(correct).
    disagree  they differ; one multinomial logistic regression gives
              P(NB right), P(NN right), P(neither right). The final category is
              NB's pick if P(NB right) >= P(NN right), else NN's, and P(correct)
              is the chosen probability.

Features for each regime start from the two log-odds (plus, when
spline_knots >= 3, restricted cubic spline terms of each, so the fit can bend)
and are added one at a time by cross-validated log loss (forward_select). All fits are plain maximum
likelihood logistic regressions with no penalty.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import HyperParams
from .features import (BASE_FEATURES, HISTORY_FEATURES, _key, add_splines, cross_fit_history, feature_info,
                       fit_history, history_features, is_spline, place_knots, row_features, spline_names)

OUTCOMES = ["neither", "nb", "nn"]          # class codes 0, 1, 2 for the disagreement model


# ---------------------------------------------------------------------------
# Labels and candidate features
# ---------------------------------------------------------------------------

def label_rows(df: pd.DataFrame, cols) -> pd.DataFrame:
    """Add agree / nb_correct / nn_correct / outcome / strata (old section 1)."""
    out = df.copy()
    for c in (cols["pred_nb"], cols["pred_nn"], cols["actual"]):
        out[c] = _key(out[c]).values
    out["agree"] = out[cols["pred_nb"]] == out[cols["pred_nn"]]
    out["nb_correct"] = (out[cols["pred_nb"]] == out[cols["actual"]]).astype(int)
    out["nn_correct"] = (out[cols["pred_nn"]] == out[cols["actual"]]).astype(int)
    out["outcome"] = np.where(out["agree"], -1,
                     np.where(out["nb_correct"] == 1, 1, np.where(out["nn_correct"] == 1, 2, 0)))
    out["strata"] = np.where(out["agree"], "A" + out["nb_correct"].astype(str), "D" + out["outcome"].astype(str))
    return out


def regimes_available(df: pd.DataFrame, n_folds: int, min_rows: int) -> Tuple[bool, bool]:
    cnt_A = df.loc[df.agree, "nb_correct"].value_counts()
    cnt_D = df.loc[~df.agree, "outcome"].value_counts()
    has_A = df.agree.sum() >= min_rows and len(cnt_A) == 2 and cnt_A.min() >= 2 * n_folds
    has_D = (~df.agree).sum() >= min_rows and len(cnt_D) == 3 and cnt_D.min() >= 2 * n_folds
    return bool(has_A), bool(has_D)


def candidate_frame(df: pd.DataFrame, cols, settings) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Row features with missing values filled by the median (the fills are saved as 'impute')."""
    RF = row_features(df, cols, settings)
    impute = {}
    for c in RF.columns:
        if RF[c].isna().any():
            impute[c] = float(RF[c].median()) if RF[c].notna().any() else 0.0
            RF[c] = RF[c].fillna(impute[c])
    return RF, impute


def candidates_for(F: pd.DataFrame, exclude: Sequence[str], base: Sequence[str] = BASE_FEATURES) -> List[str]:
    out: List[str] = []
    base = list(base)
    for c in F.columns:
        if c in base or c in exclude or is_spline(c):
            continue
        v = F[c]
        if v.isna().any() or v.nunique() < 2:
            continue
        if any(np.allclose(v.to_numpy(), F[o].to_numpy()) for o in base + out):
            continue
        out.append(c)
    return out


# ---------------------------------------------------------------------------
# Logistic regressions
# ---------------------------------------------------------------------------

def new_lr(max_iter: int = 5000):
    # Standardising first only makes the fit quicker and steadier. With no penalty the predictions are the
    # same as fitting the raw features directly.
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(C=1e12, max_iter=max_iter))


class Fitted:
    """A fitted regime model that remembers its features and reports coefficients in the features' own units."""

    def __init__(self, features, F, y, knots=None):
        self.features = list(features)
        self.knots = knots                      # spline knots (None = no spline terms)
        self.pipe = new_lr().fit(self._X(F), y)
        self.classes_ = self.pipe[-1].classes_

    def _X(self, F):
        return add_splines(F, self.knots)[self.features].to_numpy(dtype=float)

    def predict_proba(self, F):
        return self.pipe.predict_proba(self._X(F))

    def raw_coefficients(self):
        scaler, model = self.pipe[0], self.pipe[-1]
        coef = model.coef_ / scaler.scale_
        return model.intercept_ - (coef * scaler.mean_).sum(axis=1), coef     # one row per class (one if binary)

    def coefficient_dict(self) -> Dict[str, Any]:
        """In the saved-model format: agreement {const, f...}; disagreement {nb: {...}, nn: {...}} vs 'neither'."""
        intercept, coef = self.raw_coefficients()
        if coef.shape[0] == 1:
            return {"const": float(intercept[0]), **{f: float(v) for f, v in zip(self.features, coef[0])}}
        return {lab: {"const": float(intercept[j] - intercept[0]),
                      **{f: float(v) for f, v in zip(self.features, coef[j] - coef[0])}}
                for j, lab in ((1, "nb"), (2, "nn"))}


def cv_predict(X, y, folds, n_classes):
    """Class probabilities for every row from a model fitted without that row's fold."""
    P = np.zeros((len(y), n_classes))
    for k in pd.unique(folds):
        test = folds == k
        m = new_lr(2000).fit(X[~test], y[~test])
        P[np.ix_(np.flatnonzero(test), m[-1].classes_)] = m.predict_proba(X[test])
    P = np.clip(P, 1e-12, 1)
    return P / P.sum(axis=1, keepdims=True)


def cv_scores(P, y, folds):
    row_loss = -np.log(P[np.arange(len(y)), y])
    per_fold = np.array([row_loss[folds == k].mean() for k in pd.unique(folds)])
    choice = np.nan
    if P.shape[1] == 3:                                # disagreement: pick the likelier of the two models
        choose_nb = P[:, 1] >= P[:, 2]
        choice = float(np.where(choose_nb, y == 1, y == 2).mean())
    return float(row_loss.mean()), per_fold, choice


def _try(X, y, folds, n_classes):
    return cv_scores(cv_predict(X, y, folds, n_classes), y, folds)


def _run_all(jobs, n_jobs: int):
    if n_jobs == 1 or len(jobs) < 2:
        return [_try(*j) for j in jobs]
    try:
        from joblib import Parallel, delayed

        return Parallel(n_jobs=n_jobs)(delayed(_try)(*j) for j in jobs)
    except Exception as e:
        print(f"  (parallel run failed with {type(e).__name__}; continuing on one core)")
        return [_try(*j) for j in jobs]


def forward_select(F, y, folds, n_classes, candidates, hp: HyperParams, random_state: int = 42,
                   n_jobs: int = -1, verbose: bool = True, base: Sequence[str] = BASE_FEATURES):
    """Returns (chosen features, a table of the steps taken, a table of what each candidate adds on its own)."""
    y, folds = np.asarray(y), np.asarray(folds)
    if len(y) > hp.selection_max_rows:
        keep = np.sort(np.random.default_rng(random_state).choice(len(y), hp.selection_max_rows, replace=False))
        F, y, folds = F.iloc[keep], y[keep], folds[keep]
        if verbose:
            print(f"  choosing on a random sample of {hp.selection_max_rows:,} rows")
    need = math.ceil(hp.min_folds_better * len(pd.unique(folds)))
    chosen = list(base)
    loss, fold_loss, choice = _try(F[chosen].to_numpy(dtype=float), y, folds, n_classes)
    start = "(the two log-odds)" if len(chosen) == len(BASE_FEATURES) else "(the two log-odds + spline terms)"
    steps = [{"step": 0, "added": start, "log_loss": loss, "gain_%": np.nan,
              "folds_better": "", "choice_accuracy": choice}]
    remaining, first_round = [c for c in candidates if c in F.columns], None
    while remaining and len(chosen) - len(base) < hp.max_added:
        results = _run_all([(F[chosen + [c]].to_numpy(dtype=float), y, folds, n_classes) for c in remaining], n_jobs)
        table = pd.DataFrame({
            "feature": remaining,
            "log_loss": [r[0] for r in results],
            "gain_%": [100 * (loss - r[0]) / loss for r in results],
            "folds_better": [int((r[1] < fold_loss).sum()) for r in results],
            "choice_accuracy": [r[2] for r in results],
        }).sort_values("log_loss").reset_index(drop=True)
        if first_round is None:
            first_round = table
        passing = table[(table["gain_%"] >= 100 * hp.min_gain) & (table["folds_better"] >= need)]
        if passing.empty:
            break
        best = passing.iloc[0]
        chosen.append(best["feature"])
        remaining.remove(best["feature"])
        loss, fold_loss, choice = results[[r[0] for r in results].index(best["log_loss"])]
        steps.append({"step": len(steps), "added": best["feature"], "log_loss": loss, "gain_%": best["gain_%"],
                      "folds_better": f"{int(best['folds_better'])} of {len(fold_loss)}", "choice_accuracy": choice})
        if verbose:
            print(f"  step {len(steps) - 1}: + {best['feature']:<24} log loss {loss:.5f}  ({best['gain_%']:.2f}% better)")
    if first_round is None:
        first_round = pd.DataFrame(columns=["feature", "log_loss", "gain_%", "folds_better", "choice_accuracy"])
    steps, first_round = pd.DataFrame(steps), first_round.copy()
    if n_classes == 2:
        steps, first_round = steps.drop(columns="choice_accuracy"), first_round.drop(columns="choice_accuracy")
    first_round.insert(1, "what it is", [feature_info(f)[1] for f in first_round["feature"]])
    return chosen, steps, first_round


def compare(named_sets, y, folds, n_classes, extra):
    """Cross-validated scores for a few named feature sets, beside the base rate."""
    base = np.zeros((len(y), n_classes))
    for k in pd.unique(folds):
        test = folds == k
        base[test] = np.bincount(y[~test], minlength=n_classes) / (~test).sum()
    base = np.clip(base, 1e-12, 1)
    base = base / base.sum(axis=1, keepdims=True)
    rows = {}
    for name, P in [("Base rate", base)] + [(n, cv_predict(X, y, folds, n_classes)) for n, X in named_sets.items()]:
        rows[name] = {"log_loss": cv_scores(P, y, folds)[0], **extra(y, P)}
    t = pd.DataFrame(rows).T
    t["log_loss_vs_base_%"] = 100 * (1 - t["log_loss"] / t.loc["Base rate", "log_loss"])
    return t


# ---------------------------------------------------------------------------
# Fitting both regimes and deciding
# ---------------------------------------------------------------------------

def choose_and_fit(train: pd.DataFrame, F_train: pd.DataFrame, hp: HyperParams, has_A: bool, has_D: bool,
                   random_state: int = 42, n_jobs: int = -1, verbose: bool = False) -> Dict[str, Any]:
    """Both regime models from `train` alone: features from hp (fixed lists) or chosen by forward_select."""
    entry: Dict[str, Any] = {"model_A": None, "model_D": None, "steps_A": None, "steps_D": None,
                             "first_A": None, "first_D": None}
    for tag, part, target, n_classes, fixed, has in (
            ("A", train[train.agree], "nb_correct", 2, hp.features_agree, has_A),
            ("D", train[~train.agree], "outcome", 3, hp.features_disagree, has_D)):
        if not has:
            continue
        y = part[target].to_numpy().astype(int)
        knots = place_knots(F_train.loc[part.index], hp.spline_knots)   # from this regime's fitting rows
        Fp = add_splines(F_train.loc[part.index], knots)
        base = list(BASE_FEATURES) + spline_names(knots)
        if fixed is not None:      # spline terms follow spline_knots, whatever the fixed list says
            feats = list(dict.fromkeys(base + [f for f in fixed if not is_spline(f)]))
        else:
            cands = candidates_for(Fp, hp.exclude_features, base)
            feats, steps, first = forward_select(Fp, y, part["_fold"].to_numpy(), n_classes, cands, hp,
                                                 random_state=random_state, n_jobs=n_jobs, verbose=verbose,
                                                 base=base)
            entry["steps_" + tag], entry["first_" + tag] = steps, first
        m = Fitted(feats, F_train.loc[part.index], y, knots=knots)
        if list(m.classes_) != list(range(n_classes)):
            raise ValueError(f"The {'agreement' if tag == 'A' else 'disagreement'} rows used for this fit lack an "
                             f"outcome (found {list(m.classes_)}): too few rows of some outcome in this fold.")
        entry["model_" + tag] = m
    return entry


def decide(frame: pd.DataFrame, F: pd.DataFrame, mA, mD, cols) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    out["regime"] = np.where(frame["agree"], "agree", "disagree")
    out["p_nb_right"] = np.nan
    out["p_nn_right"] = np.nan
    out["p_neither"] = np.nan
    a = frame["agree"].values
    if a.any() and mA is not None:
        pa = mA.predict_proba(F.loc[frame.index[a]])[:, 1]
        out.loc[a, ["p_nb_right", "p_nn_right"]] = np.c_[pa, pa]
        out.loc[a, "p_neither"] = 1 - pa
    if (~a).any() and mD is not None:
        P = mD.predict_proba(F.loc[frame.index[~a]])
        out.loc[~a, "p_neither"] = P[:, 0]
        out.loc[~a, "p_nb_right"] = P[:, 1]
        out.loc[~a, "p_nn_right"] = P[:, 2]
    choose_nb = out["p_nb_right"] >= out["p_nn_right"]
    out["chosen_from"] = np.where(~a, np.where(choose_nb, "NB", "NN"), "both")
    out["final_pred"] = np.where(choose_nb | a, frame[cols["pred_nb"]], frame[cols["pred_nn"]])
    out["p_correct"] = np.where(choose_nb, out["p_nb_right"], out["p_nn_right"])
    return out


def fold_features(train: pd.DataFrame, test: pd.DataFrame, RF: pd.DataFrame, cols, settings):
    """Feature frames for one fold: training rows' history cross-fitted among the other folds, the
    test rows looked up in tables built from the training rows only. Nothing from the test fold
    reaches the models that score it."""
    F_train = RF.loc[train.index].join(cross_fit_history(train, train["_fold"], cols, settings))
    F_test = RF.loc[test.index].join(history_features(test, fit_history(train, cols, settings), cols, settings))
    return F_train, F_test


# ---------------------------------------------------------------------------
# Final model (all rows) in the saved-model format
# ---------------------------------------------------------------------------

def mle(X, y, multinomial):
    """statsmodels maximum-likelihood fit with standard errors; None if unavailable or it does not settle."""
    try:
        import statsmodels.api as sm
        from statsmodels.tools import sm_exceptions
    except ImportError:
        return None
    try:
        with warnings.catch_warnings():
            for name in ("ConvergenceWarning", "PerfectSeparationWarning", "HessianInversionWarning"):
                if hasattr(sm_exceptions, name):
                    warnings.simplefilter("error", category=getattr(sm_exceptions, name))
            warnings.simplefilter("error", category=RuntimeWarning)
            r = (sm.MNLogit(y, X) if multinomial else sm.Logit(y, X)).fit(disp=0, maxiter=500)
        ok = np.isfinite(np.asarray(r.params, dtype=float)).all() and np.isfinite(np.asarray(r.bse, dtype=float)).all()
        return r if ok else None
    except Exception:
        return None


def _add_const(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X.insert(0, "const", 1.0)
    return X


def final_fit(df: pd.DataFrame, F_final: pd.DataFrame, features_A, features_D, has_A: bool, has_D: bool,
              knots_A=None, knots_D=None):
    """Refit both regimes on all rows. Returns (coef_A, coef_D, tables) - tables hold statsmodels
    summaries (coef, std_err, z, p_value) where available."""
    coef_A = coef_D = None
    tables: Dict[str, Any] = {}
    if has_A:
        rows = df.index[df.agree]
        FA = add_splines(F_final.loc[rows], knots_A)
        XA = _add_const(FA[features_A])
        y = df.loc[rows, "nb_correct"].astype(int)
        r = mle(XA, y, multinomial=False)
        if r is not None:
            coef_A = {k: float(v) for k, v in r.params.items()}
            tables["agree"] = pd.DataFrame({"coef": r.params, "std_err": r.bse, "z": r.params / r.bse,
                                            "p_value": r.pvalues})
        else:
            coef_A = Fitted(features_A, FA, y.to_numpy()).coefficient_dict()
            tables["agree"] = pd.Series(coef_A).to_frame("coef")
    if has_D:
        rows = df.index[~df.agree]
        FD = add_splines(F_final.loc[rows], knots_D)
        XD = _add_const(FD[features_D])
        y = df.loc[rows, "outcome"].astype(int)
        r = mle(XD, y, multinomial=True)
        if r is not None:
            pD = r.params                 # columns 0 -> outcome 1 (nb), 1 -> outcome 2 (nn)
            coef_D = {"nb": {k: float(v) for k, v in pD.iloc[:, 0].items()},
                      "nn": {k: float(v) for k, v in pD.iloc[:, 1].items()}}
            parts = []
            for j, label in enumerate(["NB right vs. neither", "NN right vs. neither"]):
                t = pd.DataFrame({"coef": r.params.iloc[:, j], "std_err": r.bse.iloc[:, j],
                                  "z": r.params.iloc[:, j] / r.bse.iloc[:, j], "p_value": r.pvalues.iloc[:, j]})
                t.index = pd.MultiIndex.from_product([[label], t.index])
                parts.append(t)
            tables["disagree"] = pd.concat(parts)
        else:
            coef_D = Fitted(features_D, FD, y.to_numpy()).coefficient_dict()
            tables["disagree"] = pd.DataFrame(coef_D)
    return coef_A, coef_D, tables


def package_model(df, F_final, cols, hp: HyperParams, impute, features_A, features_D, coef_A, coef_D,
                  has_A: bool, has_D: bool, knots_A=None, knots_D=None) -> Dict[str, Any]:
    """The coefficient file (same 'with-features' format as the old repo)."""
    settings = hp.feature_settings()
    used = list(dict.fromkeys((features_A or []) + (features_D or [])))
    needs_history = any(f in HISTORY_FEATURES for f in used)

    def ranges(rows, features, knots):
        Fr = add_splines(F_final.loc[rows], knots)
        return {f: [float(v) for v in np.quantile(Fr[f], [0.005, 0.995])] for f in features if not is_spline(f)}

    return {
        "format": "with-features",
        "clip_eps": hp.clip_eps, "confidence_scale": "0-1",
        "settings": settings,
        "columns": cols,
        "impute": {f: impute[f] for f in used if f in impute},
        "history": fit_history(df, cols, settings) if needs_history else None,
        "agree": {"features": list(features_A), "coefficients": coef_A, "knots": knots_A,
                  "feature_ranges": ranges(df.index[df.agree], features_A, knots_A)} if has_A else None,
        "disagree": {"features": list(features_D), "reference_outcome": "neither", "coefficients": coef_D,
                     "knots": knots_D,
                     "feature_ranges": ranges(df.index[~df.agree], features_D, knots_D)} if has_D else None,
        "n_rows": int(len(df)), "n_agree": int(df.agree.sum()), "n_disagree": int((~df.agree).sum()),
    }

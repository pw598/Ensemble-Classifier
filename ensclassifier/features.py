"""Feature definitions and the scoring function (ported from the shared feature
cell of ensemble_calibration_with_features.ipynb / ensemble_scoring_with_features.ipynb).

New items must get every feature built exactly as it was built for fitting, so
notebooks 02, 03 and 04 all use this one module.

Changes from the old cell (because of the new NB/NN output format):
  * column names come from make_columns(level_columns) (the joined input's
    "NB ..." / "NN ..." columns) instead of per-model templates;
  * margins are used as they are (they can now be negative: the predicted
    prefix's score minus the best competing prefix); the old log-odds transform
    would have collapsed every negative margin onto one value;
  * nn_log_entropy is gone (the new NN does not report entropy).
  * optional restricted cubic spline terms of lo_nb / lo_nn (hyperparameter
    spline_knots), so P(correct) can bend where accuracy is not a straight
    line in the log-odds (e.g. the NN's top end). Knots are placed per regime
    at quantiles of the fitting rows' log-odds and saved with the model.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

BASE_FEATURES = ["lo_nb", "lo_nn"]          # always in the model
PAIR_SEP = " || "                           # joins the two picks into one key for the pair-history table

FEATURE_INFO = {    # name: (group, what it is)
    "lo_nb":                ("base", "Naive Bayes confidence, as log-odds"),
    "lo_nn":                ("base", "Neural network confidence, as log-odds"),
    "lo_nb_x_nn":           ("combinations", "The two log-odds multiplied: one model's confidence counts for more when the other is unsure"),
    "lo_min":               ("combinations", "The lower of the two log-odds"),
    "lo_max":               ("combinations", "The higher of the two log-odds"),
    "lo_gap":               ("combinations", "How far apart the two log-odds are"),
    "nb_more_confident":    ("combinations", "1 if Naive Bayes states the higher confidence, else 0"),
    "nb_pinned":            ("combinations", "1 if the Naive Bayes confidence is at its ceiling, else 0"),
    "nn_pinned":            ("combinations", "1 if the network's confidence is at its ceiling, else 0"),
    "agree_depth":          ("agreement", "How many levels of the hierarchy, counted from the top, the two picks share"),
    "same_parent":          ("agreement", "1 if the two picks differ only at the last level (siblings), else 0"),
    "nb_child_given_parent": ("parent levels", "Naive Bayes confidence at this level relative to the level above (log ratio)"),
    "nn_child_given_parent": ("parent levels", "Network confidence at this level relative to the level above (log ratio)"),
    "nb_oov_rate":          ("readability", "oov_rate (NB): share of the description's words Naive Bayes did not recognise"),
    "nn_oov_rate":          ("readability", "oov_rate (NN): share of the description's words the network did not recognise"),
    "nb_log_tokens":        ("readability", "Length of the description as Naive Bayes counted it (log of the word count)"),
    "nn_log_tokens":        ("readability", "Length of the description as the network counted it (log of the word count)"),
    "nb_margin":            ("runner-up", "Naive Bayes: the predicted category's score minus the best competitor's"),
    "nn_margin":            ("runner-up", "Network: the predicted category's score minus the best competitor's"),
    "nb_cat_accuracy":      ("category history", "How often Naive Bayes has been right when it predicted this category (log-odds)"),
    "nn_cat_accuracy":      ("category history", "How often the network has been right when it predicted this category (log-odds)"),
    "nb_cat_size":          ("category history", "How common the category Naive Bayes predicted is among the labelled rows (log of its share)"),
    "nn_cat_size":          ("category history", "How common the category the network predicted is among the labelled rows (log of its share)"),
    "nb_conf_vs_category":  ("category history", "Naive Bayes log-odds minus its usual log-odds for this category"),
    "nn_conf_vs_category":  ("category history", "Network log-odds minus its usual log-odds for this category"),
    "pair_nb_rate":         ("category history", "For this pair of conflicting picks, how often Naive Bayes has been the right one (log-odds)"),
    "pair_nn_rate":         ("category history", "For this pair of conflicting picks, how often the network has been the right one (log-odds)"),
}
HISTORY_FEATURES = [f for f, (g, _) in FEATURE_INFO.items() if g == "category history"]

SPLINE_ON = ("lo_nb", "lo_nn")              # the log-odds that get spline terms
SPLINE_QUANTILES = (0.05, 0.95)             # knots spread evenly between these quantiles


def spline_names(knots: Optional[Dict[str, Sequence[float]]]) -> List[str]:
    """Column names of the spline terms for a knots dict ({"lo_nb": [...], "lo_nn": [...]})."""
    return [f"{v}_rcs{j}" for v, k in (knots or {}).items() for j in range(1, len(k) - 1)]


def is_spline(name: str) -> bool:
    return any(name.startswith(v + "_rcs") for v in SPLINE_ON)


def place_knots(F: pd.DataFrame, n_knots: int) -> Optional[Dict[str, List[float]]]:
    """Knots for each of SPLINE_ON at evenly spaced quantiles of F (the fitting rows; no labels used).
    None when splines are off (n_knots < 3); a variable whose values are too concentrated to give
    3 distinct knots gets none."""
    if n_knots < 3:
        return None
    out = {}
    for v in SPLINE_ON:
        x = F[v].to_numpy(dtype=float)
        x = x[np.isfinite(x)]
        if len(x) == 0:
            continue
        k = np.unique(np.round(np.quantile(x, np.linspace(*SPLINE_QUANTILES, n_knots)), 10))
        if len(k) >= 3:
            out[v] = [float(t) for t in k]
    return out or None


def rcs_basis(x, knots) -> List[np.ndarray]:
    """Restricted (natural) cubic spline terms (k - 2 of them for k knots): curved between the knots,
    straight beyond the outer ones. x itself is not included (it is already a feature)."""
    x = np.asarray(x, dtype=float)
    k = len(knots)
    t1, tk, tk1 = knots[0], knots[-1], knots[-2]
    cube = lambda u: np.clip(u, 0, None) ** 3
    scale = (tk - t1) ** 2
    return [(cube(x - tj) - cube(x - tk1) * (tk - tj) / (tk - tk1) + cube(x - tk) * (tk1 - tj) / (tk - tk1)) / scale
            for tj in knots[:k - 2]]


def add_splines(F: pd.DataFrame, knots: Optional[Dict[str, Sequence[float]]]) -> pd.DataFrame:
    """F with the spline terms for `knots` added (a copy; F unchanged). No-op when knots is None."""
    if not knots:
        return F
    F = F.copy()
    for v, k in knots.items():
        for j, col in enumerate(rcs_basis(F[v].to_numpy(dtype=float), k), start=1):
            F[f"{v}_rcs{j}"] = col
    return F


def make_columns(level_columns: Sequence[str]) -> Dict[str, Any]:
    """Names of the joined input's columns that the features read (saved with the model)."""
    levels = list(level_columns)
    L, top = len(levels), levels[-1]
    cols: Dict[str, Any] = {"levels": levels, "actual": f"Actual {top}"}
    for tag, TAG in (("nb", "NB"), ("nn", "NN")):
        cols[f"pred_{tag}"] = f"{TAG} Predicted {top}"
        cols[f"conf_{tag}"] = f"{TAG} L{L} Confidence"
        cols[f"{tag}_pred_level"] = [f"{TAG} Predicted {c}" for c in levels]
        cols[f"{tag}_conf_level"] = [f"{TAG} L{d} Confidence" for d in range(1, L + 1)]
        cols[f"{tag}_margin"] = f"{TAG} L{L} Margin"
        cols[f"{tag}_oov"] = f"{TAG} oov_rate"
        cols[f"{tag}_tokens"] = f"{TAG} n_tokens"
    return cols


def feature_info(name):
    if name in FEATURE_INFO:
        return FEATURE_INFO[name]
    if is_spline(name):
        who = "Naive Bayes" if name.startswith("lo_nb") else "Network"
        return ("base", f"{who} log-odds, curve term {name.rsplit('rcs', 1)[1]} (lets P(correct) bend)")
    if name.startswith(("lo_nb_L", "lo_nn_L")):
        who = "Naive Bayes" if name.startswith("lo_nb") else "Network"
        return ("parent levels", f"{who} confidence at level {name.rsplit('L', 1)[1]} of the hierarchy, as log-odds")
    return ("other", "")


def to_logit(p, eps):
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p) - np.log1p(-p)


def expit(z):
    z = np.asarray(z, dtype=float)
    return np.where(z >= 0, 1 / (1 + np.exp(-np.abs(z))), np.exp(-np.abs(z)) / (1 + np.exp(-np.abs(z))))


def softmax(z, axis=1):
    z = np.asarray(z, dtype=float)
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def _key(s):
    # A category as text, the same whichever way the file was read.
    return pd.Series(s).astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def _levels(frame, cols) -> List[int]:
    """Indices of the levels (0-based) whose picks are present for both models."""
    out = []
    for d, (a, b) in enumerate(zip(cols["nb_pred_level"], cols["nn_pred_level"])):
        if a in frame.columns and b in frame.columns:
            out.append(d)
        else:
            break
    return out


def _number(frame, cols, key):
    name = cols.get(key)
    return pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float) if name in frame.columns else None


def row_features(frame, cols, settings):
    eps, pin = settings["clip_eps"], settings["pin_eps"]
    F = pd.DataFrame(index=frame.index)
    p_nb = pd.to_numeric(frame[cols["conf_nb"]], errors="coerce").to_numpy(dtype=float)
    p_nn = pd.to_numeric(frame[cols["conf_nn"]], errors="coerce").to_numpy(dtype=float)
    a, c = to_logit(p_nb, eps), to_logit(p_nn, eps)
    F["lo_nb"], F["lo_nn"] = a, c
    F["lo_nb_x_nn"] = a * c
    F["lo_min"], F["lo_max"], F["lo_gap"] = np.minimum(a, c), np.maximum(a, c), np.abs(a - c)
    F["nb_more_confident"] = (a > c).astype(float)
    F["nb_pinned"] = (p_nb >= 1 - pin).astype(float)
    F["nn_pinned"] = (p_nn >= 1 - pin).astype(float)

    levels = _levels(frame, cols)
    if len(levels) >= 2:
        same = np.ones(len(frame), dtype=bool)
        depth = np.zeros(len(frame))
        for d in levels:
            same &= (_key(frame[cols["nb_pred_level"][d]]).values
                     == _key(frame[cols["nn_pred_level"][d]]).values)
            depth += same
        F["agree_depth"] = depth
        F["same_parent"] = (depth == len(levels) - 1).astype(float)
        for tag, p_here in (("nb", p_nb), ("nn", p_nn)):
            for d in levels[:-1]:
                name = cols[tag + "_conf_level"][d]
                if name in frame.columns:
                    F[f"lo_{tag}_L{d + 1}"] = to_logit(pd.to_numeric(frame[name], errors="coerce"), eps)
            parent = cols[tag + "_conf_level"][levels[-2]]
            if parent in frame.columns:
                p_parent = pd.to_numeric(frame[parent], errors="coerce").to_numpy(dtype=float)
                F[tag + "_child_given_parent"] = np.log(np.clip(p_here, eps, 1) / np.clip(p_parent, eps, 1))

    for tag in ("nb", "nn"):
        v = _number(frame, cols, tag + "_oov")
        if v is not None:
            F[tag + "_oov_rate"] = v
        v = _number(frame, cols, tag + "_tokens")
        if v is not None:
            F[tag + "_log_tokens"] = np.log1p(np.clip(v, 0, None))
        v = _number(frame, cols, tag + "_margin")
        if v is not None:
            F[tag + "_margin"] = np.clip(v, -1.0, 1.0)
    return F


def fit_history(frame, cols, settings):
    eps = settings["clip_eps"]
    nb, nn, actual = _key(frame[cols["pred_nb"]]), _key(frame[cols["pred_nn"]]), _key(frame[cols["actual"]])
    lo = {"nb": to_logit(pd.to_numeric(frame[cols["conf_nb"]], errors="coerce"), eps),
          "nn": to_logit(pd.to_numeric(frame[cols["conf_nn"]], errors="coerce"), eps)}
    ok = {"nb": (nb.values == actual.values).astype(float), "nn": (nn.values == actual.values).astype(float)}
    hist = {"prior": {"n_rows": int(len(frame))}, "cat_size": {k: int(v) for k, v in actual.value_counts().items()}}
    for tag, pred in (("nb", nb), ("nn", nn)):
        t = (pd.DataFrame({"k": pred.values, "ok": ok[tag], "lo": lo[tag]})
               .groupby("k").agg(n=("ok", "size"), right=("ok", "sum"), lo_sum=("lo", "sum")))
        hist[tag + "_cat"] = {k: [int(n), float(r), float(s)] for k, n, r, s in zip(t.index, t["n"], t["right"], t["lo_sum"])}
        hist["prior"][tag + "_acc"] = float(ok[tag].mean()) if len(frame) else 0.5
        hist["prior"]["lo_" + tag] = float(lo[tag].mean()) if len(frame) else 0.0
    dis = nb.values != nn.values
    hist["pair"] = {}
    hist["prior"]["pair_nb"] = float(ok["nb"][dis].mean()) if dis.any() else 0.5
    hist["prior"]["pair_nn"] = float(ok["nn"][dis].mean()) if dis.any() else 0.5
    if dis.any():
        t = (pd.DataFrame({"k": (nb[dis] + PAIR_SEP + nn[dis]).values, "nb": ok["nb"][dis], "nn": ok["nn"][dis]})
               .groupby("k").agg(n=("nb", "size"), nb=("nb", "sum"), nn=("nn", "sum")))
        hist["pair"] = {k: [int(n), float(x), float(y)] for k, n, x, y in zip(t.index, t["n"], t["nb"], t["nn"])}
    return hist


def _lookup(table, keys, width):
    if not table:
        return np.zeros((len(keys), width))
    t = pd.DataFrame.from_dict(table, orient="index")
    return t.reindex(np.asarray(keys)).fillna(0.0).to_numpy(dtype=float)


def history_features(frame, hist, cols, settings):
    m, eps = float(settings["smoothing"]), settings["clip_eps"]
    F = pd.DataFrame(index=frame.index)
    prior = hist["prior"]
    picks = {"nb": _key(frame[cols["pred_nb"]]), "nn": _key(frame[cols["pred_nn"]])}
    for tag in ("nb", "nn"):
        n, right, lo_sum = _lookup(hist[tag + "_cat"], picks[tag].values, 3).T
        F[tag + "_cat_accuracy"] = to_logit((right + m * prior[tag + "_acc"]) / (n + m), eps)
        count = _lookup({k: [v] for k, v in hist["cat_size"].items()}, picks[tag].values, 1)[:, 0]
        F[tag + "_cat_size"] = np.log((count + 1.0) / (prior["n_rows"] + 1.0))
        own = to_logit(pd.to_numeric(frame[cols["conf_" + tag]], errors="coerce"), eps)
        F[tag + "_conf_vs_category"] = own - (lo_sum + m * prior["lo_" + tag]) / (n + m)
    dis = picks["nb"].values != picks["nn"].values
    F["pair_nb_rate"] = np.nan
    F["pair_nn_rate"] = np.nan        # only defined where the picks conflict
    if dis.any():
        n, nb_right, nn_right = _lookup(hist["pair"], (picks["nb"][dis] + PAIR_SEP + picks["nn"][dis]).values, 3).T
        F.loc[dis, "pair_nb_rate"] = to_logit((nb_right + m * prior["pair_nb"]) / (n + m), eps)
        F.loc[dis, "pair_nn_rate"] = to_logit((nn_right + m * prior["pair_nn"]) / (n + m), eps)
    return F


def cross_fit_history(frame, folds, cols, settings):
    """History features for every row, each looked up in tables built without its own fold."""
    folds = np.asarray(folds)
    parts = []
    for k in pd.unique(folds):
        inside = folds == k
        parts.append(history_features(frame[inside], fit_history(frame[~inside], cols, settings), cols, settings))
    return pd.concat(parts).loc[frame.index]


def linear_score(coefs, F):
    z = np.full(len(F), float(coefs["const"]))
    for name, value in coefs.items():
        if name != "const":
            z = z + float(value) * F[name].to_numpy(dtype=float)
    return z


def build_features(frame, model):
    cols, settings = model["columns"], model["settings"]
    F = row_features(frame, cols, settings)
    if model.get("history"):
        F = F.join(history_features(frame, model["history"], cols, settings))
    for name, value in (model.get("impute") or {}).items():
        if name in F.columns:
            F[name] = F[name].fillna(value)
    return F


def score_frame(frame, model):
    """Final pick and probabilities for every row, from a saved model (coefficient file)."""
    cols = model["columns"]
    F = build_features(frame, model)
    agree = _key(frame[cols["pred_nb"]]).values == _key(frame[cols["pred_nn"]]).values
    n = len(frame)
    p_nb, p_nn, p_neither = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    status = np.full(n, "scored", dtype=object)
    for regime, rows in (("agree", agree), ("disagree", ~agree)):
        if not rows.any():
            continue
        part = model.get(regime)
        if not part:
            status[rows] = f"unscored: no {regime}ment model in coefficient file"
            continue
        missing = [f for f in part["features"] if f not in F.columns and not is_spline(f)]
        if missing:
            raise KeyError(f"The {regime}ment model uses {missing}, which cannot be built here: the input "
                           "is missing the columns they need. Build it with notebook 01 from the NB and NN "
                           "prediction files.")
        Fr = add_splines(F.loc[rows], part.get("knots"))
        X = Fr[part["features"]]
        ok = X.notna().all(axis=1).to_numpy()
        where = np.flatnonzero(rows)
        status[where[~ok]] = "unscored: a value the model needs is missing"
        idx, X = where[ok], X[ok]
        if regime == "agree":
            p = expit(linear_score(part["coefficients"], X))
            p_nb[idx], p_nn[idx], p_neither[idx] = p, p, 1 - p
        else:
            P = softmax(np.c_[np.zeros(len(X)), linear_score(part["coefficients"]["nb"], X),
                              linear_score(part["coefficients"]["nn"], X)], axis=1)
            p_neither[idx], p_nb[idx], p_nn[idx] = P[:, 0], P[:, 1], P[:, 2]
    scored = status == "scored"
    choose_nb = p_nb >= p_nn
    raw_nb, raw_nn = frame[cols["pred_nb"]].astype(str).to_numpy(), frame[cols["pred_nn"]].astype(str).to_numpy()
    return pd.DataFrame({
        "regime": np.where(agree, "agree", "disagree"),
        "status": status,
        "final_pred": np.where(scored, np.where(choose_nb, raw_nb, raw_nn), None),
        "chosen_from": np.where(scored, np.where(agree, "both", np.where(choose_nb, "NB", "NN")), ""),
        "p_correct": np.where(scored, np.where(choose_nb, p_nb, p_nn), np.nan),
        "p_nb_right": p_nb, "p_nn_right": p_nn, "p_neither": p_neither,
    }, index=frame.index)


def final_paths(frame, scored, cols, name_levels: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """'Predicted <level>' for every level, taken from the chosen model's path
    (and 'Predicted <name level>' when the input carries the models' names)."""
    take_nb = (scored["chosen_from"] != "NN").to_numpy()   # 'both' and 'NB' -> NB's path (identical when they agree)
    ok = scored["status"].eq("scored").to_numpy()
    out = {}
    for lvl, a, b in zip(cols["levels"], cols["nb_pred_level"], cols["nn_pred_level"]):
        out[f"Predicted {lvl}"] = np.where(ok, np.where(take_nb, frame[a].astype(str), frame[b].astype(str)), None)
    for name in name_levels or []:
        a, b = f"NB Predicted {name}", f"NN Predicted {name}"
        if a in frame.columns and b in frame.columns:
            out[f"Predicted {name}"] = np.where(ok, np.where(take_nb, frame[a], frame[b]), None)
    return pd.DataFrame(out, index=frame.index)

"""Scoring new items with a saved ensemble model, and the ensemble's output table.

Output columns (comma-separated CSV, like the NB and NN repos' outputs):

    ID, [fold], [Actual Level 1-4 ID],
    Predicted Level 1-4 ID           the final path (from the chosen model's prediction)
    [Predicted Level 1-4 Name]       when the inputs carried the names
    p_correct                        probability the final category is correct
    chosen_from                      both | NB | NN
    regime, status
    p_nb_right, p_nn_right, p_neither
    NB Predicted Level 4 ID, NN Predicted Level 4 ID, NB L4 Confidence, NN L4 Confidence
    [carried columns, e.g. Vallen ID, FullDesc, CleanDesc]
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .features import _key, build_features, final_paths, score_frame, to_logit

OUTPUT_PROBS = ["p_correct", "chosen_from", "regime", "status", "p_nb_right", "p_nn_right", "p_neither"]


def output_table(frame: pd.DataFrame, scored: pd.DataFrame, cols, level_columns: Sequence[str],
                 name_columns: Sequence[str] = (), id_col: str = "ID", labelled: bool = False,
                 fold_col: Optional[str] = None, carry_cols: Sequence[str] = ()) -> pd.DataFrame:
    if "status" not in scored.columns:
        scored = scored.assign(status="scored")
    parts = [frame[[id_col]].reset_index(drop=True)]
    if fold_col and fold_col in frame.columns:
        parts.append(frame[[fold_col]].reset_index(drop=True))
    if labelled:
        act = [f"Actual {c}" for c in level_columns if f"Actual {c}" in frame.columns]
        parts.append(frame[act].reset_index(drop=True))
    parts.append(final_paths(frame, scored, cols, name_columns).reset_index(drop=True))
    parts.append(scored[[c for c in OUTPUT_PROBS if c in scored.columns]].reset_index(drop=True))
    parts.append(frame[[cols["pred_nb"], cols["pred_nn"], cols["conf_nb"], cols["conf_nn"]]].reset_index(drop=True))
    keep = [c for c in carry_cols if c in frame.columns and c != id_col]
    if keep:
        parts.append(frame[keep].reset_index(drop=True))
    return pd.concat(parts, axis=1)


def for_plots(table: pd.DataFrame, level_columns: Sequence[str]) -> pd.DataFrame:
    """The output table with p_correct as the deepest level's 'L{d} Confidence', so the NB/NN
    repos' bucket tables and plots (evaluation.py) work unchanged on the deepest level."""
    out = table.copy()
    out[f"L{len(level_columns)} Confidence"] = out["p_correct"].astype(float)
    return out


def check_inputs(df: pd.DataFrame, cols) -> pd.DataFrame:
    """Status per row before scoring: missing prediction / invalid confidence (old scoring cell 7)."""
    out = df.copy()
    for col in (cols["conf_nb"], cols["conf_nn"]):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    missing_pred = out[[cols["pred_nb"], cols["pred_nn"]]].isna().any(axis=1)
    bad_conf = (out[[cols["conf_nb"], cols["conf_nn"]]].isna().any(axis=1)
                | ~out[cols["conf_nb"]].between(0, 1) | ~out[cols["conf_nn"]].between(0, 1))
    out["status"] = "scored"
    out.loc[bad_conf, "status"] = "unscored: invalid confidence"
    out.loc[missing_pred, "status"] = "unscored: missing prediction"
    return out


def score_items(df: pd.DataFrame, model: Dict[str, Any]) -> pd.DataFrame:
    """score_frame on the valid rows; every row keeps a status."""
    cols = model["columns"]
    work = check_inputs(df, cols)
    scored = pd.DataFrame(index=work.index)
    scored["regime"] = np.where(_key(work[cols["pred_nb"]]).values == _key(work[cols["pred_nn"]]).values,
                                "agree", "disagree")
    scored["status"] = work["status"]
    for col in ["final_pred", "chosen_from", "p_correct", "p_nb_right", "p_nn_right", "p_neither"]:
        scored[col] = np.nan if col.startswith("p_") else None
    valid = work["status"] == "scored"
    if valid.any():
        s = score_frame(work.loc[valid], model)
        for col in ["status", "final_pred", "chosen_from", "p_correct", "p_nb_right", "p_nn_right", "p_neither"]:
            scored.loc[valid, col] = s[col]
    return scored


# ---------------------------------------------------------------------------
# Checks on a new batch (old scoring sections 4b, 4c, 5)
# ---------------------------------------------------------------------------

def drift_summary(fit_metadata: Dict[str, Any], df: pd.DataFrame, scored: pd.DataFrame, model) -> pd.DataFrame:
    """Confidence quantiles and agreement rate, fitting data vs. this batch."""
    cols = model["columns"]
    ok = scored["status"] == "scored"
    agree = scored["regime"] == "agree"
    rows = {}
    for name, m in (("all", ok), ("agree", ok & agree), ("disagree", ok & ~agree)):
        g = df.loc[m]
        if not len(g):
            continue
        rows[name] = {"rows": int(m.sum()),
                      "NB median conf": float(pd.to_numeric(g[cols["conf_nb"]]).median()),
                      "NN median conf": float(pd.to_numeric(g[cols["conf_nn"]]).median()),
                      "mean p_correct": float(scored.loc[m, "p_correct"].astype(float).mean())}
    t = pd.DataFrame(rows).T
    t.loc["agreement rate (this batch)", "rows"] = float(agree[ok].mean()) if ok.any() else np.nan
    fit = fit_metadata or {}
    if fit.get("n_rows"):
        t.loc["agreement rate (fitting data)", "rows"] = fit["n_agree"] / fit["n_rows"]
    return t


def feature_range_check(df: pd.DataFrame, model) -> pd.DataFrame:
    """Share of items outside the 0.5%-99.5% range each chosen feature covered in fitting."""
    cols = model["columns"]
    valid = (check_inputs(df, cols)["status"] == "scored").to_numpy()
    agree = _key(df[cols["pred_nb"]]).values == _key(df[cols["pred_nn"]]).values
    F = build_features(df.loc[valid], model)
    rows = []
    for regime, mask in (("agree", agree[valid]), ("disagree", ~agree[valid])):
        part = model.get(regime)
        if not part:
            continue
        for f, (lo, hi) in (part.get("feature_ranges") or {}).items():
            if f in F.columns:
                v = F.loc[mask, f].to_numpy(dtype=float)
                v = v[np.isfinite(v)]
                rows.append({"regime": regime, "feature": f, "fit_lo": lo, "fit_hi": hi,
                             "share_outside": float(((v < lo) | (v > hi)).mean()) if len(v) else np.nan})
    t = pd.DataFrame(rows)
    if len(t):
        t["flag"] = np.where(t["share_outside"] > 0.05, "more than 5% outside", "")
    return t


def unseen_categories(df: pd.DataFrame, model) -> Dict[str, int]:
    hist = model.get("history")
    if not hist:
        return {}
    cols = model["columns"]
    return {"NB picks with no history": int((~_key(df[cols["pred_nb"]]).isin(hist["nb_cat"])).sum()),
            "NN picks with no history": int((~_key(df[cols["pred_nn"]]).isin(hist["nn_cat"])).sum())}


def batch_summary(scored: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Expected accuracy and errors, overall / per regime, and by P(correct) band."""
    ok = scored["status"] == "scored"
    s = scored.loc[ok].copy()
    s["p"] = s["p_correct"].astype(float)
    rows = {}
    for name, m in (("all", s.index), ("agree", s.index[s["regime"] == "agree"]),
                    ("disagree", s.index[s["regime"] == "disagree"])):
        g = s.loc[m]
        if not len(g):
            continue
        sd = float(np.sqrt((g["p"] * (1 - g["p"])).sum()))
        rows[name] = {"items": len(g), "expected_accuracy": g["p"].mean(),
                      "expected_wrong": (1 - g["p"]).sum(), "expected_wrong_pm_2sd": 2 * sd,
                      "expected_neither_right": g["p_neither"].astype(float).where(g["regime"] == "disagree").sum(),
                      "chosen_NB": int((g["chosen_from"] == "NB").sum()),
                      "chosen_NN": int((g["chosen_from"] == "NN").sum())}
    head = pd.DataFrame(rows).T
    bands = pd.cut(s["p"], [0, .5, .7, .8, .9, .95, .99, 1], include_lowest=True)
    t = s.groupby(bands, observed=False).agg(items=("p", "size"), mean_p=("p", "mean"))
    t["expected_errors"] = s.groupby(bands, observed=False)["p"].apply(lambda v: (1 - v).sum())
    t["share"] = t["items"] / max(len(s), 1)
    t.index = t.index.astype(str)
    return head, t


# ---------------------------------------------------------------------------
# Accuracy helpers (identical to the NB/NN repos' predict.py; used by evaluation.py)
# ---------------------------------------------------------------------------

def accuracy_by_level(pred: pd.DataFrame, level_columns: Sequence[str]) -> Dict[str, float]:
    """Path-prefix accuracy: level d is correct when levels 1..d all match."""
    out, ok = {}, None
    for d, col in enumerate(level_columns, start=1):
        hit = (pred[f"Predicted {col}"].astype(str).to_numpy()
               == pred[f"Actual {col}"].astype(str).to_numpy())
        ok = hit if ok is None else (ok & hit)
        out[f"L{d} Accuracy"] = float(ok.mean()) if len(ok) else float("nan")
    return out


def correct_flags(pred: pd.DataFrame, level_columns: Sequence[str]) -> pd.DataFrame:
    flags, ok = {}, None
    for d, col in enumerate(level_columns, start=1):
        hit = (pred[f"Predicted {col}"].astype(str).to_numpy()
               == pred[f"Actual {col}"].astype(str).to_numpy())
        ok = hit if ok is None else (ok & hit)
        flags[f"L{d} Correct"] = ok
    return pd.DataFrame(flags, index=pred.index)

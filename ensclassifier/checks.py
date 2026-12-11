"""Checks on rows the ensemble did not learn from (sections 2 and 6 of the old
calibration notebook): reliability, choice against simple rules, calibration
overall / per regime / per outcome / for mismatched confidences / per category,
items no choice can fix, and stability across folds.

Every function takes H: the labelled rows with the ensemble's out-of-sample
columns (regime, chosen_from, final_pred, p_correct, p_nb_right, p_nn_right,
p_neither), the labels added by fitting.label_rows, the fold in "_fold" and
"final_correct".
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .features import BASE_FEATURES, to_logit


# ---------------------------------------------------------------------------
# Basic statistics (numpy only)
# ---------------------------------------------------------------------------

def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    phat = k / n
    denom = 1 + z ** 2 / n
    centre = (phat + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(phat * (1 - phat) / n + z ** 2 / (4 * n ** 2)) / denom
    return centre - half, centre + half


def log_loss(y, p, eps=1e-12) -> float:
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def multi_log_loss(y, P, eps=1e-12) -> float:
    P = np.clip(np.asarray(P, dtype=float), eps, 1)
    P = P / P.sum(axis=1, keepdims=True)
    return float(-np.log(P[np.arange(len(y)), np.asarray(y, dtype=int)]).mean())


def brier(y, p) -> float:
    return float(np.mean((np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2))


def auc(y, p) -> float:
    """Area under the ROC curve (rank-based, ties averaged)."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    n1, n0 = y.sum(), len(y) - y.sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = pd.Series(p).rank(method="average").to_numpy()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def binom_two_sided(k: int, n: int) -> float:
    """Exact two-sided sign-test p-value for k successes of n at p = 0.5."""
    if n == 0:
        return float("nan")
    logs = np.array([math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + n * math.log(0.5)
                     for i in range(n + 1)])
    keep = logs <= logs[k] + math.log1p(1e-7)
    return float(min(1.0, np.exp(logs[keep]).sum()))


def calibration_slope_intercept(y, p) -> Tuple[float, Tuple[float, float], float, Tuple[float, float]]:
    """Logistic recalibration y ~ a + b * logit(p) by Newton's method, with 95% Wald intervals.
    Ideal: intercept 0, slope 1."""
    y = np.asarray(y, dtype=float)
    X = np.c_[np.ones(len(y)), to_logit(p, 1e-12)]
    def loglik(b):
        z = X @ b
        return float((y * z - np.logaddexp(0, z)).sum())

    beta = np.zeros(2)
    ll = loglik(beta)
    for _ in range(100):
        mu = 1 / (1 + np.exp(-(X @ beta)))
        W = mu * (1 - mu)
        H = X.T @ (X * W[:, None]) + 1e-12 * np.eye(2)
        step = np.linalg.solve(H, X.T @ (y - mu))
        t = 1.0
        while t > 1e-6 and loglik(beta + t * step) < ll - 1e-12:   # step-halving
            t /= 2
        beta = beta + t * step
        new_ll = loglik(beta)
        if abs(new_ll - ll) < 1e-10 or np.abs(t * step).max() < 1e-10:
            break
        ll = new_ll
    mu = 1 / (1 + np.exp(-(X @ beta)))
    cov = np.linalg.inv(X.T @ (X * (mu * (1 - mu))[:, None]))
    se = np.sqrt(np.diag(cov))
    return (beta[0], (beta[0] - 1.96 * se[0], beta[0] + 1.96 * se[0]),
            beta[1], (beta[1] - 1.96 * se[1], beta[1] + 1.96 * se[1]))


def reliability_table(y, p, n_bins=10) -> pd.DataFrame:
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 2:
        edges = np.array([p.min(), p.max() + 1e-12])
    idx = np.clip(np.digitize(p, edges[1:-1], right=True), 0, len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        m = idx == b
        n = int(m.sum())
        if n == 0:
            continue
        k = y[m].sum()
        lo, hi = wilson(k, n)
        rows.append(dict(n=n, mean_pred=p[m].mean(), observed=k / n, ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows)


def ece(y, p, n_bins) -> float:
    t = reliability_table(y, p, n_bins)
    return float((t["n"] * (t["mean_pred"] - t["observed"]).abs()).sum() / t["n"].sum())


def plot_reliability(ax, y, p, label, n_bins=10, **kw):
    t = reliability_table(y, p, n_bins)
    ax.errorbar(t["mean_pred"], t["observed"],
                yerr=[np.clip(t["observed"] - t["ci_lo"], 0, None), np.clip(t["ci_hi"] - t["observed"], 0, None)],
                fmt="o-", capsize=3, label=label, **kw)
    return t


# ---------------------------------------------------------------------------
# Section 2: describe, and each model's raw calibration
# ---------------------------------------------------------------------------

def describe(df: pd.DataFrame) -> pd.DataFrame:
    A, D = df[df["agree"]], df[~df["agree"]]
    return pd.Series({
        "Rows": len(df),
        "Agreement rate": df["agree"].mean(),
        "NB accuracy (all rows)": df["nb_correct"].mean(),
        "NN accuracy (all rows)": df["nn_correct"].mean(),
        "Accuracy when they agree": A["nb_correct"].mean() if len(A) else np.nan,
        "Disagreement rows": len(D),
        "  NB right": (D["outcome"] == 1).mean() if len(D) else np.nan,
        "  NN right": (D["outcome"] == 2).mean() if len(D) else np.nan,
        "  Neither right": (D["outcome"] == 0).mean() if len(D) else np.nan,
        "Best possible accuracy (either right)": ((df["nb_correct"] == 1) | (df["nn_correct"] == 1)).mean(),
    }).to_frame("value")


def plot_raw_calibration(df: pd.DataFrame, cols, n_bins=10, n_bins_dis=6):
    A, D = df[df["agree"]], df[~df["agree"]]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, conf, ok, name in [(axes[0], cols["conf_nb"], "nb_correct", "NB"),
                               (axes[1], cols["conf_nn"], "nn_correct", "NN")]:
        if len(A) >= 50:
            plot_reliability(ax, A[ok], A[conf], "Models agree", n_bins=n_bins)
        if len(D) >= 50:
            plot_reliability(ax, D[ok], D[conf], "Models disagree", n_bins=n_bins_dis)
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
        ax.set(xlabel=f"{name} stated confidence", ylabel=f"{name} observed accuracy",
               title=f"{name}: stated vs. actual, by regime", xlim=(0, 1.02), ylim=(0, 1.02))
        ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Section 6
# ---------------------------------------------------------------------------

def _out_of_sample(data, target_rows, fit, columns, holdout: bool):
    """Probabilities for target_rows from simple models fitted without them: on the other folds
    ("folds"), or on the fitting rows ("holdout"), as the ensemble itself was."""
    if holdout:
        m = fit(data[~data["_hold"]])
        return m.predict_proba(target_rows[columns].to_numpy(dtype=float))
    parts = []
    for k in sorted(target_rows["_fold"].unique()):
        test = target_rows[target_rows["_fold"] == k]
        m = fit(data[data["_fold"] != k])
        parts.append(pd.DataFrame(m.predict_proba(test[columns].to_numpy(dtype=float)), index=test.index))
    return pd.concat(parts).loc[target_rows.index].to_numpy()


def baselines(H: pd.DataFrame, data: pd.DataFrame, holdout: bool = False) -> Dict[str, Any]:
    """Out-of-sample 'simple' models for the comparisons in 6a/6b: each model calibrated on its own,
    and the two-confidence model of the earlier notebooks (no extra features).

    data: every evaluated row with labels, '_fold', '_hold' and the lo_nb / lo_nn features
    (Evaluation.baseline_data())."""
    from .fitting import new_lr

    out: Dict[str, Any] = {}
    hd, ha = H[~H.agree], H[H.agree]
    plain = lambda col, target: (lambda train: new_lr().fit(train[[col]].to_numpy(dtype=float), train[target].to_numpy()))
    if len(hd):
        out["pnb_ind"] = _out_of_sample(data, hd, plain("lo_nb", "nb_correct"), ["lo_nb"], holdout)[:, 1]
        out["pnn_ind"] = _out_of_sample(data, hd, plain("lo_nn", "nn_correct"), ["lo_nn"], holdout)[:, 1]
        out["two_D"] = _out_of_sample(data, hd, lambda train: new_lr().fit(
            train.loc[~train.agree, BASE_FEATURES].to_numpy(dtype=float),
            train.loc[~train.agree, "outcome"].to_numpy().astype(int)), BASE_FEATURES, holdout)
    if len(ha):
        out["two_A"] = _out_of_sample(data, ha, lambda train: new_lr().fit(
            train.loc[train.agree, BASE_FEATURES].to_numpy(dtype=float),
            train.loc[train.agree, "nb_correct"].to_numpy()), BASE_FEATURES, holdout)[:, 1]
    return out


def choice_table(H: pd.DataFrame, base: Dict[str, Any], cols) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """6a: accuracy on disagreements of simple rules vs. the ensemble, plus the paired sign test."""
    hd = H[~H.agree]
    if not len(hd):
        return pd.DataFrame(), {}
    two = base["two_D"]
    two_right = np.where(two[:, 1] >= two[:, 2], hd["nb_correct"], hd["nn_correct"]) == 1
    rules = {
        "Always NB": hd["nb_correct"].values == 1,
        "Always NN": hd["nn_correct"].values == 1,
        "Higher raw confidence": np.where(hd[cols["conf_nb"]] >= hd[cols["conf_nn"]], hd["nb_correct"], hd["nn_correct"]) == 1,
        "Higher individually calibrated conf.": np.where(base["pnb_ind"] >= base["pnn_ind"], hd["nb_correct"], hd["nn_correct"]) == 1,
        "Two confidences only": two_right,
        "Ensemble": hd["final_correct"].values == 1,
        "Oracle (ceiling)": (hd["nb_correct"] | hd["nn_correct"]).values == 1,
    }
    n_d = len(hd)
    t = pd.DataFrame({
        "accuracy_on_disagreements": {k: v.mean() for k, v in rules.items()},
        "ci_lo": {k: wilson(v.sum(), n_d)[0] for k, v in rules.items()},
        "ci_hi": {k: wilson(v.sum(), n_d)[1] for k, v in rules.items()},
    })
    acc_agree = H.loc[H.agree, "final_correct"].sum()
    t["overall_accuracy"] = {k: (acc_agree + v.sum()) / len(H) for k, v in rules.items()}
    alt = np.where(two[:, 1] >= two[:, 2], "NB", "NN")
    differ = alt != hd["chosen_from"].values
    ens_right = int(hd["final_correct"].values[differ].sum())
    alt_right = int(two_right[differ].sum())
    sign = {"items_choosing_differently": int(differ.sum()), "ensemble_right": ens_right,
            "two_confidence_right": alt_right,
            "sign_test_p": binom_two_sided(ens_right, ens_right + alt_right) if ens_right + alt_right else np.nan,
            "chose_nb_share": float((hd["chosen_from"] == "NB").mean())}
    return t, sign


def calibration_tables(H: pd.DataFrame, base: Dict[str, Any], n_bins=10, n_bins_dis=6) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """6b: calibration of P(correct) overall / per regime, and what the extra features bought."""
    rows = {}
    for name, frame, nb_ in [("All items", H, n_bins), ("Agree", H[H.agree], n_bins), ("Disagree", H[~H.agree], n_bins_dis)]:
        if len(frame) < 20 or frame["final_correct"].nunique() < 2:
            continue
        y, p = frame["final_correct"].values, frame["p_correct"].values.astype(float)
        try:
            a, aci, s, sci = calibration_slope_intercept(y, p)
        except Exception:                                  # e.g. (nearly) perfect separation
            a, aci, s, sci = np.nan, (np.nan, np.nan), np.nan, (np.nan, np.nan)
        rows[name] = {"n": len(y), "errors": int((1 - y).sum()), "mean_pred": p.mean(), "observed": y.mean(),
                      "log_loss": log_loss(y, p), "brier": brier(y, p), "auc": auc(y, p),
                      "ece": ece(y, p, nb_),
                      "cal_intercept": a, "int_ci": f"{aci[0]:+.2f} to {aci[1]:+.2f}",
                      "cal_slope": s, "slope_ci": f"{sci[0]:.2f} to {sci[1]:.2f}"}
    gain = {}
    ha, hd = H[H.agree], H[~H.agree]
    if "two_A" in base and len(ha) >= 20:
        y = ha["final_correct"].values
        for label, p in (("Agree: two confidences only", base["two_A"]), ("Agree: ensemble", ha["p_correct"].values.astype(float))):
            gain[label] = {"log_loss": log_loss(y, p), "brier": brier(y, p), "auc": auc(y, p), "accuracy": y.mean()}
    if "two_D" in base and len(hd) >= 20:
        two = base["two_D"]
        two_right = np.where(two[:, 1] >= two[:, 2], hd["nb_correct"], hd["nn_correct"]) == 1
        y3 = hd["outcome"].to_numpy().astype(int)
        P_ens = hd[["p_neither", "p_nb_right", "p_nn_right"]].to_numpy(dtype=float)
        for label, P, right in (("Disagree: two confidences only", two, two_right),
                                ("Disagree: ensemble", P_ens, hd["final_correct"].values == 1)):
            p_chosen = np.maximum(P[:, 1], P[:, 2])
            gain[label] = {"log_loss": multi_log_loss(y3, P), "brier": brier(right.astype(int), p_chosen),
                           "auc": auc(right.astype(int), p_chosen), "accuracy": right.mean()}
    return pd.DataFrame(rows).T, pd.DataFrame(gain).T


CONF_BANDS = (0.0, 0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999, 1.0)


def _band_labels(edges):
    return [f"{a:g}-{b:g}" for a, b in zip(edges[:-1], edges[1:])]


def _gap_rows(g, p_cols):
    """One band: count, accuracy and, for each probability column, its mean and gap (observed - mean)."""
    y = g["final_correct"].to_numpy(dtype=float)
    n = len(y)
    row = {"n": n, "errors": int(n - y.sum()), "accuracy": y.mean() if n else np.nan}
    for label, col in p_cols.items():
        p = g[col].to_numpy(dtype=float)
        sd = np.sqrt((p * (1 - p)).sum())
        row[f"{label} mean_p"] = p.mean() if n else np.nan
        row[f"{label} gap"] = y.mean() - p.mean() if n else np.nan
        row[f"{label} z"] = (y.sum() - p.sum()) / sd if n and sd > 0 else np.nan
    return row


def confidence_bands(H: pd.DataFrame, base: Dict[str, Any], cols, edges: Sequence[float] = CONF_BANDS,
                     min_rows: int = 1) -> Dict[str, pd.DataFrame]:
    """Calibration of P(correct) within bands of each model's OWN raw confidence (finer at the top).

    The reliability plots group items by the ensemble's output, where a fitted logistic regression is
    calibrated almost by construction. Grouping by an input instead shows whether P(correct) follows
    accuracy where accuracy is not a straight line in that input's log-odds (e.g. the NN's top end).
    gap = observed accuracy - mean P(correct): positive = under-confident, negative = over-confident;
    z = that gap in standard errors (|z| > 2 is worth a look). For agreement items the straight-line
    two-confidence model ("straight") is shown beside the ensemble."""
    edges = list(edges)
    bins = np.r_[edges[:-1], np.inf]
    labels = _band_labels(edges)
    out: Dict[str, pd.DataFrame] = {}
    for regime, frame in (("Agree", H[H.agree]), ("Disagree", H[~H.agree])):
        if len(frame) < 20:
            continue
        frame = frame.copy()
        frame["p_correct"] = frame["p_correct"].astype(float)
        p_cols = {"ensemble": "p_correct"}
        if regime == "Agree" and "two_A" in base and len(base["two_A"]) == len(frame):
            frame["_straight"] = base["two_A"]
            p_cols["straight"] = "_straight"
        for tag in ("nb", "nn"):
            conf = pd.to_numeric(frame[cols["conf_" + tag]], errors="coerce").to_numpy(dtype=float)
            band = pd.cut(conf, bins, right=False, labels=labels)
            rows = {lab: _gap_rows(frame[band == lab], p_cols) for lab in labels if (band == lab).sum() >= min_rows}
            t = pd.DataFrame(rows).T
            t.index.name = f"{tag.upper()} confidence"
            t["n"], t["errors"] = t["n"].astype(int), t["errors"].astype(int)
            out[f"{regime}: by {tag.upper()} confidence"] = t
    return out


def coverage_at(H: pd.DataFrame, base: Dict[str, Any], thresholds: Sequence[float] = (0.9, 0.95, 0.98)) -> pd.DataFrame:
    """Items reaching each P(correct) threshold and their actual accuracy, per regime
    (agreement items also for the straight-line two-confidence model)."""
    sets = [("All", H, H["p_correct"].astype(float).to_numpy()),
            ("Agree", H[H.agree], H.loc[H.agree, "p_correct"].astype(float).to_numpy()),
            ("Disagree", H[~H.agree], H.loc[~H.agree, "p_correct"].astype(float).to_numpy())]
    if "two_A" in base and len(base["two_A"]) == int(H.agree.sum()):
        sets.insert(2, ("Agree, straight-line model", H[H.agree], np.asarray(base["two_A"], dtype=float)))
    rows = []
    for name, frame, p in sets:
        y = frame["final_correct"].to_numpy()
        for t in thresholds:
            m = p >= t
            rows.append({"items": name, "threshold": t, "n": int(m.sum()),
                         "share_of_items": m.mean() if len(m) else np.nan,
                         "mean_p": p[m].mean() if m.any() else np.nan,
                         "accuracy": y[m].mean() if m.any() else np.nan})
    return pd.DataFrame(rows).set_index(["items", "threshold"])


def plot_calibration(H: pd.DataFrame, eval_name: str, n_bins=10, n_bins_dis=6):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    plot_reliability(axes[0], H["final_correct"], H["p_correct"], "All items", n_bins=n_bins)
    if H.agree.sum() >= 50:
        plot_reliability(axes[0], H.loc[H.agree, "final_correct"], H.loc[H.agree, "p_correct"], "Agree", n_bins=n_bins)
    if (~H.agree).sum() >= 50:
        plot_reliability(axes[0], H.loc[~H.agree, "final_correct"], H.loc[~H.agree, "p_correct"], "Disagree",
                         n_bins=n_bins_dis)
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set(xlim=(0, 1.02), ylim=(0, 1.02), xlabel="Predicted P(final category correct)",
                ylabel="Observed accuracy", title=f"{eval_name} reliability (95% Wilson CIs)")
    axes[0].legend(loc="lower right")
    pb = np.linspace(0, 1, 41)
    for m, lab in [(H.agree, "Agree"), (~H.agree, "Disagree")]:
        if m.sum() > 0:
            axes[1].hist(H.loc[m, "p_correct"].astype(float), bins=pb, alpha=0.6, density=True, label=lab)
    axes[1].set(title="Where each regime's probabilities fall", xlabel="P(correct)", ylabel="Density")
    axes[1].legend()
    fig.tight_layout()
    return fig


def outcome_calibration(H: pd.DataFrame, eval_name: str, n_bins_dis=6):
    """6c: P(NB right), P(NN right), P(neither) each against whether it happened (disagreements)."""
    hdd = H[~H.agree]
    if len(hdd) < 50:
        return None, pd.DataFrame()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    tabs = {}
    for ax, (col, code_, name) in zip(axes, [("p_nb_right", 1, "NB right"), ("p_nn_right", 2, "NN right"),
                                              ("p_neither", 0, "Neither right")]):
        y = (hdd["outcome"] == code_).astype(int).values
        p = hdd[col].values.astype(float)
        tabs[name] = {"mean_pred": p.mean(), "observed": y.mean(), "ece": ece(y, p, n_bins_dis)}
        plot_reliability(ax, y, p, name, n_bins=n_bins_dis)
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set(xlim=(0, 1.02), ylim=(0, 1.02), xlabel=f"Predicted P({name})", ylabel="Observed rate",
               title=f"Disagreement {eval_name.lower()}: {name}")
    fig.tight_layout()
    return fig, pd.DataFrame(tabs).T


def _calib_group_table(frame, masks, y_col, p_col):
    rows = []
    for name, m in masks.items():
        g = frame[m]
        n = len(g)
        if n == 0:
            rows.append(dict(group=name, n=0))
            continue
        k = g[y_col].sum()
        exp_k = g[p_col].sum()
        lo, hi = wilson(k, n)
        sd = np.sqrt((g[p_col] * (1 - g[p_col])).sum())
        rows.append(dict(group=name, n=n, errors=int(n - k), mean_pred=g[p_col].mean(), observed=k / n,
                         ci_lo=lo, ci_hi=hi, gap=k / n - g[p_col].mean(),
                         z=(k - exp_k) / sd if sd > 0 else np.nan))
    return pd.DataFrame(rows).set_index("group")


def mismatch_check(fit_part: pd.DataFrame, hold_part: pd.DataFrame, title: str, cols, min_cell: int = 20):
    """6d: calibration by NB x NN confidence quartile (cut points from the fitting rows)."""
    q_nb = np.quantile(fit_part[cols["conf_nb"]], [0.25, 0.5, 0.75])
    q_nn = np.quantile(fit_part[cols["conf_nn"]], [0.25, 0.5, 0.75])
    h = hold_part.copy()
    h["p"] = h["p_correct"].astype(float)
    h["nb_q"] = np.digitize(h[cols["conf_nb"]], q_nb) + 1
    h["nn_q"] = np.digitize(h[cols["conf_nn"]], q_nn) + 1
    gap = np.full((4, 4), np.nan)
    cnt = np.zeros((4, 4), dtype=int)
    for i in range(1, 5):
        for j in range(1, 5):
            g = h[(h.nb_q == i) & (h.nn_q == j)]
            cnt[i - 1, j - 1] = len(g)
            if len(g) >= min_cell:
                gap[i - 1, j - 1] = g["final_correct"].mean() - g["p"].mean()
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    lim = max(0.05, np.nanmax(np.abs(gap)) if np.isfinite(gap).any() else 0.05)
    im = ax.imshow(gap, cmap="RdBu", vmin=-lim, vmax=lim, origin="lower")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, (f"{gap[i, j]:+.3f}\n" if np.isfinite(gap[i, j]) else "") + f"n={cnt[i, j]}",
                    ha="center", va="center", fontsize=9,
                    color="white" if np.isfinite(gap[i, j]) and abs(gap[i, j]) > 0.6 * lim else "black")
    ax.set_xticks(range(4), ["Q1 (low)", "Q2", "Q3", "Q4 (high)"])
    ax.set_yticks(range(4), ["Q1 (low)", "Q2", "Q3", "Q4 (high)"])
    ax.set(xlabel="NN confidence quartile", ylabel="NB confidence quartile", title=f"{title}: observed - predicted")
    fig.colorbar(im, ax=ax, label="red = overconfident")
    fig.tight_layout()
    masks = {
        "NB above NN by >=2 quartiles": (h.nb_q - h.nn_q) >= 2,
        "NN above NB by >=2 quartiles": (h.nn_q - h.nb_q) >= 2,
        "Quartiles within 1": (h.nb_q - h.nn_q).abs() <= 1,
        "Both high (Q4, Q4)": (h.nb_q == 4) & (h.nn_q == 4),
        "Both low (Q1, Q1)": (h.nb_q == 1) & (h.nn_q == 1),
    }
    return fig, _calib_group_table(h, masks, "final_correct", "p")


def by_category(H: pd.DataFrame, actual_col: str) -> Tuple[pd.DataFrame, str]:
    """6e: calibration by actual category, sorted by z."""
    Hp = H.assign(p=H["p_correct"].astype(float))
    t = (Hp.groupby(actual_col)
           .agg(n=("final_correct", "size"), errors=("final_correct", lambda s: int((1 - s).sum())),
                disagree_share=("agree", lambda s: 1 - s.mean()),
                mean_pred=("p", "mean"), observed=("final_correct", "mean")))
    var = Hp.groupby(actual_col)["p"].apply(lambda s: (s * (1 - s)).sum())
    t["gap"] = t["observed"] - t["mean_pred"]
    t["z"] = (t["gap"] * t["n"]) / np.sqrt(var.replace(0, np.nan))
    t = t.sort_values("z")
    note = (f"{len(t):,} categories. Share with |z| above 2: {(t['z'].abs() > 2).mean():.1%} "
            f"(about 5% is what chance alone gives); above 3: {(t['z'].abs() > 3).mean():.1%}.")
    return (pd.concat([t.head(10), t.tail(10)]) if len(t) > 20 else t), note


def neither_bands(H: pd.DataFrame) -> pd.DataFrame:
    """6f: disagreement items by P(neither)."""
    hdd = H[~H.agree]
    if not len(hdd):
        return pd.DataFrame()
    bands = pd.cut(hdd["p_neither"].astype(float), [0, 0.25, 0.5, 0.75, 1.0], include_lowest=True)
    t = hdd.groupby(bands, observed=False).agg(items=("outcome", "size"), mean_p_neither=("p_neither", "mean"),
                                               observed_neither=("outcome", lambda s: (s == 0).mean()))
    t.index = t.index.astype(str)
    return t


def fold_performance(h: pd.DataFrame) -> Dict[str, float]:
    y, p = h["final_correct"].values, h["p_correct"].values.astype(float)
    r = {"mean_pred": p.mean(), "observed": y.mean(), "log_loss": log_loss(y, p)}
    try:
        _, _, slope, ci = calibration_slope_intercept(y, p)
        r.update({"cal_slope": slope, "slope_ci_lo": ci[0], "slope_ci_hi": ci[1]})
    except Exception:
        r.update({"cal_slope": np.nan, "slope_ci_lo": np.nan, "slope_ci_hi": np.nan})
    return r


def fold_stability(H: pd.DataFrame, fold_models: List[Dict[str, Any]], split_col: str = "_fold"):
    """6g: per fold, the features/coefficients of the models fitted without it and how they did on it.
    fold_models: [{"fold": k, "agree": {features, coefficients}, "disagree": {...}}, ...]"""
    out = {}
    rows = []
    for e in fold_models:
        if not e.get("agree"):
            continue
        h = H[(H[split_col] == e["fold"]) & H.agree]
        row = {"fold": str(e["fold"]), "rows": len(h), "errors": int((1 - h["final_correct"]).sum()),
               **e["agree"]["coefficients"]}
        if len(h):
            row.update(fold_performance(h))
        rows.append(row)
    if rows:
        out["agree"] = pd.DataFrame(rows)
    coef_rows, perf_rows = [], []
    for e in fold_models:
        if not e.get("disagree"):
            continue
        h = H[(H[split_col] == e["fold"]) & ~H.agree]
        crow = {"fold": str(e["fold"])}
        for lab in ("nb", "nn"):
            crow.update({f"{lab}: {k}": v for k, v in e["disagree"]["coefficients"][lab].items()})
        coef_rows.append(crow)
        prow = {"fold": str(e["fold"]), "rows": len(h), "nb_right": int((h["outcome"] == 1).sum()),
                "nn_right": int((h["outcome"] == 2).sum()), "neither": int((h["outcome"] == 0).sum())}
        if len(h):
            prow["chose_nb"] = float((h["chosen_from"] == "NB").mean())
            prow.update(fold_performance(h))
        perf_rows.append(prow)
    if coef_rows:
        out["disagree_coefficients"] = pd.DataFrame(coef_rows)
        out["disagree_performance"] = pd.DataFrame(perf_rows)
    return out

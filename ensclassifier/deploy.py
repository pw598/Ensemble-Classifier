"""Training the deployable ensemble on every labelled row (old sections 4 and 7).

Features for each regime are chosen by forward selection on all rows (or taken
from features_agree / features_disagree), with the category-history features
cross-fitted by fold so the coefficients are learned from honest feature values.
Both regimes are then refit by maximum likelihood (statsmodels, with standard
errors). The lookup tables saved for scoring new items are built from all rows.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import HyperParams
from .features import (BASE_FEATURES, add_splines, build_features, cross_fit_history, expit, linear_score, make_columns,
                       score_frame, softmax)
from .fitting import (candidate_frame, choose_and_fit, final_fit, label_rows, package_model,
                      regimes_available)


def prepare_training_rows(df: pd.DataFrame, level_columns: Sequence[str], fold_col: str = "fold",
                          n_folds: int = 5, random_state: int = 42, min_regime_rows: int = 100):
    """Labelled rows with labels and a fold for each (the input's own folds, else stratified random)."""
    cols = make_columns(level_columns)
    needed = [cols["pred_nb"], cols["pred_nn"], cols["conf_nb"], cols["conf_nn"], cols["actual"]]
    out = label_rows(df.dropna(subset=needed).reset_index(drop=True), cols)
    if fold_col in out.columns:
        out["_fold"] = out[fold_col].astype(int)
        source = f"the input's {fold_col!r} column"
    else:
        from sklearn.model_selection import StratifiedKFold

        out["_fold"] = -1
        for i, (_, idx) in enumerate(StratifiedKFold(n_folds, shuffle=True, random_state=random_state)
                                     .split(np.zeros(len(out)), out["strata"])):
            out.iloc[idx, out.columns.get_loc("_fold")] = i
        source = f"{n_folds} stratified random folds"
    has_A, has_D = regimes_available(out, out["_fold"].nunique(), min_regime_rows)
    if not (has_A or has_D):
        raise ValueError("Neither regime has enough data (rows, and examples of every outcome) to fit.")
    excluded = (out.agree & (not has_A)) | (~out.agree & (not has_D))
    out = out.loc[~excluded].reset_index(drop=True)
    info = {"rows": int(len(out)), "rows_dropped_missing": int(len(df) - len(out) - excluded.sum()),
            "rows_in_unfitted_regime": int(excluded.sum()), "folds_from": source,
            "regimes_fitted": {"agree": has_A, "disagree": has_D}}
    return out, cols, has_A, has_D, info


def train_final(df: pd.DataFrame, level_columns: Sequence[str], hp: HyperParams, fold_col: str = "fold",
                n_folds: int = 5, random_state: int = 42, min_regime_rows: int = 100, n_jobs: int = -1,
                verbose: bool = True) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Returns (model - the coefficient file contents, report - tables and counts for the notebook)."""
    data, cols, has_A, has_D, info = prepare_training_rows(df, level_columns, fold_col, n_folds,
                                                          random_state, min_regime_rows)
    settings = hp.feature_settings()
    RF, impute = candidate_frame(data, cols, settings)
    F_final = RF.join(cross_fit_history(data, data["_fold"], cols, settings))
    if verbose:
        print(f"{len(data):,} rows (agree {int(data.agree.sum()):,}, disagree {int((~data.agree).sum()):,}); "
              f"folds from {info['folds_from']}")
    entry = choose_and_fit(data, F_final, hp, has_A, has_D, random_state=random_state, n_jobs=n_jobs,
                           verbose=verbose)
    feats_A = entry["model_A"].features if entry["model_A"] else None
    feats_D = entry["model_D"].features if entry["model_D"] else None
    knots_A = entry["model_A"].knots if entry["model_A"] else None
    knots_D = entry["model_D"].knots if entry["model_D"] else None
    coef_A, coef_D, tables = final_fit(data, F_final, feats_A, feats_D, has_A, has_D, knots_A, knots_D)
    model = package_model(data, F_final, cols, hp, impute, feats_A, feats_D, coef_A, coef_D, has_A, has_D,
                          knots_A, knots_D)

    # Sanity check: the saved coefficients, applied by score_frame to honest (cross-fitted) features,
    # give the same probabilities as the fitted models.
    if has_A:
        a = data.agree.to_numpy()
        p_fit = expit(linear_score(coef_A, add_splines(F_final.loc[a], knots_A)))
        p_ref = entry["model_A"].predict_proba(F_final.loc[a])[:, 1]
        info["agree_max_diff_vs_selection_fit"] = float(np.abs(p_fit - p_ref).max()) if a.any() else 0.0
    scored = score_frame(data, model)
    info["scored_status"] = scored["status"].value_counts().to_dict()

    report = {"info": info, "tables": tables,
              "steps_agree": entry["steps_A"], "first_round_agree": entry["first_A"],
              "steps_disagree": entry["steps_D"], "first_round_disagree": entry["first_D"],
              "features_agree": feats_A, "features_disagree": feats_D,
              "knots_agree": knots_A, "knots_disagree": knots_D,
              "scored_training_rows": data.join(scored.drop(columns=["regime"]))}
    return model, report

"""Evaluation (and grid search) of the ensemble with on-disk checkpoints.

Same layout and resume behaviour as the NB and NN repos. An evaluation lives in
outputs/evaluation_<ts>/:

    evaluation_config.json        evaluation settings, columns, candidate list
    dataset/data.parquet          the exact labelled rows evaluated (joined NB + NN
                                  out-of-fold predictions, with labels and folds)
    dataset/metadata.json         where they came from (incl. both models' sidecars)
    predictions/candidate_<k>/split_<s>.parquet
                                  the ensemble's out-of-sample decisions for one
                                  candidate on one fold, written as soon as done
    predictions/candidate_<k>/split_<s>.json
                                  the features and coefficients of the models that
                                  scored that fold (for the stability check)
    results.csv, split_metrics.csv
    best/                         exported predictions, bucket tables, checks, plots

"folds" (default): for each fold, the other folds do everything - build the
category-history tables, choose the features (when nest_feature_choice), fit
both regimes - and the fold left out is scored. The folds are the NB/NN
out-of-fold files' own folds.
"holdout": a stratified random hold-out of holdout_frac is scored once by
models built from the remaining rows.

Resume: point RESUME_FROM at the folder; finished (candidate, fold) files are
skipped, new grid candidates are appended.
"""

from __future__ import annotations

import gc
import json
import os
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import paths
from .config import EvalSettings, HyperParams
from .data import PreparedInput, write_json
from .features import final_paths, make_columns
from .fitting import (candidate_frame, choose_and_fit, decide, fold_features, label_rows,
                      regimes_available)

ROW_COL = "_row"
LOWER_IS_BETTER = {"log_loss", "brier", "ece"}


def _atomic_parquet(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _metrics(h: pd.DataFrame) -> Dict[str, float]:
    from .checks import brier, ece, log_loss

    y = h["final_correct"].to_numpy()
    p = h["p_correct"].to_numpy(dtype=float)
    out = {"n_rows": int(len(h)), "accuracy": float(y.mean()) if len(y) else np.nan,
           "mean_p_correct": float(p.mean()) if len(p) else np.nan,
           "log_loss": log_loss(y, p) if len(y) else np.nan, "brier": brier(y, p) if len(y) else np.nan,
           "ece": ece(y, p, 10) if len(y) > 20 else np.nan}
    d = h[~h["agree"]]
    out["choice_accuracy"] = float(d["final_correct"].mean()) if len(d) else np.nan
    out["agree_log_loss"] = log_loss(h.loc[h["agree"], "final_correct"], h.loc[h["agree"], "p_correct"]) \
        if h["agree"].any() else np.nan
    out["disagree_log_loss"] = log_loss(d["final_correct"], d["p_correct"]) if len(d) else np.nan
    return out


class Evaluation:
    """One evaluation folder. Create with Evaluation.create(...) or Evaluation.open(...)."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        cfg = json.loads((self.folder / "evaluation_config.json").read_text())
        self.config = cfg
        self.ev = EvalSettings(**cfg["eval"])
        self.level_columns = cfg["level_columns"]
        self.name_columns = cfg.get("name_columns") or []
        self.id_col = cfg.get("id_col", "ID")
        self.cols = make_columns(self.level_columns)
        self.candidates = [HyperParams.from_dict(c) for c in cfg["candidates"]]
        self.grid_search = cfg["grid_search"]
        self._data: Optional[pd.DataFrame] = None
        self._rf_cache: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    split_col = "fold"

    @property
    def data(self) -> pd.DataFrame:
        if self._data is None:
            self._data = pd.read_parquet(self.folder / "dataset" / "data.parquet")
        return self._data

    @property
    def split_ids(self) -> List[int]:
        if self.ev.evaluation == "holdout":
            return [0]
        return sorted(int(v) for v in self.data["_fold"].unique())

    def _pred_path(self, cand: int, split: int) -> Path:
        return self.folder / "predictions" / f"candidate_{cand:03d}" / f"split_{split}.parquet"

    def is_done(self, cand: int, split: int) -> bool:
        return self._pred_path(cand, split).is_file()

    # ------------------------------------------------------------------
    @classmethod
    def create(cls, prepared: PreparedInput, candidates: Sequence[HyperParams], ev: EvalSettings,
               level_columns: Sequence[str], name_columns: Sequence[str] = (), id_col: str = "ID",
               grid_search: bool = False, folder: Optional[Path] = None) -> "Evaluation":
        cols = make_columns(level_columns)
        df = prepared.df.copy()
        needed = [cols["pred_nb"], cols["pred_nn"], cols["conf_nb"], cols["conf_nn"], cols["actual"]]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            raise KeyError(f"The input is missing {missing}: build it with notebook 01 in labelled mode.")
        n0 = len(df)
        df = df.dropna(subset=needed).reset_index(drop=True)
        df = label_rows(df, cols)
        if ev.evaluation == "folds":
            if ev.fold_col not in df.columns:
                raise KeyError(f"EVALUATION = 'folds' but the input has no {ev.fold_col!r} column. "
                               "Use the out-of-fold files, or EVALUATION = 'holdout'.")
            df["_fold"] = df[ev.fold_col].astype(int)
            df["_hold"] = False
        else:
            from sklearn.model_selection import StratifiedKFold, train_test_split

            strata = df["strata"] if df["strata"].value_counts().min() >= 2 else np.where(df["agree"], "A", "D")
            df["_fold"] = -1
            for i, (_, idx) in enumerate(StratifiedKFold(ev.n_folds, shuffle=True, random_state=ev.random_state)
                                         .split(np.zeros(len(df)), strata)):
                df.iloc[idx, df.columns.get_loc("_fold")] = i
            _, hold_idx = train_test_split(np.arange(len(df)), test_size=ev.holdout_frac, stratify=strata,
                                           random_state=ev.random_state)
            df["_hold"] = False
            df.iloc[hold_idx, df.columns.get_loc("_hold")] = True
        n_folds = df["_fold"].nunique()
        has_A, has_D = regimes_available(df, n_folds, ev.min_regime_rows)
        if not (has_A or has_D):
            raise ValueError("Neither regime has enough data (rows, and examples of every outcome) to fit.")
        excluded = (df.agree & (not has_A)) | (~df.agree & (not has_D))
        df = df.loc[~excluded].reset_index(drop=True)
        df[ROW_COL] = np.arange(len(df))

        folder = folder or paths.new_folder(paths.OUTPUTS_DIR, "evaluation_")
        (folder / "dataset").mkdir(parents=True, exist_ok=True)
        _atomic_parquet(df, folder / "dataset" / "data.parquet")
        write_json(folder / "dataset" / "metadata.json", prepared.metadata)
        cfg = {
            "created": folder.name.replace("evaluation_", ""),
            "grid_search": bool(grid_search),
            "eval": ev.to_dict(),
            "level_columns": list(level_columns),
            "name_columns": list(name_columns),
            "id_col": id_col,
            "candidates": [c.to_dict() for c in candidates],
            "n_rows": int(len(df)),
            "rows_dropped_missing": int(n0 - len(prepared.df.dropna(subset=needed))),
            "regimes_fitted": {"agree": has_A, "disagree": has_D},
            "rows_in_unfitted_regime": int(excluded.sum()),
            "input": {k: prepared.metadata.get(k) for k in ("nb_file", "nn_file", "loaded_from", "mode")},
        }
        write_json(folder / "evaluation_config.json", cfg)
        print(f"[evaluation] created {folder}: {len(df):,} rows, {n_folds} folds, "
              f"regimes fitted: agree={has_A}, disagree={has_D}")
        return cls(folder)

    @classmethod
    def open(cls, name: str, candidates: Optional[Sequence[HyperParams]] = None,
             ev: Optional[EvalSettings] = None) -> "Evaluation":
        folder = paths.find_folder(name, paths.OUTPUTS_DIR, prefix="evaluation_")
        e = cls(folder)
        if ev is not None:
            keys = ["evaluation", "fold_col"] + (["holdout_frac", "n_folds", "random_state"]
                                                 if ev.evaluation == "holdout" else [])
            a = {k: getattr(ev, k) for k in keys}
            b = {k: getattr(e.ev, k) for k in keys}
            if a != b:
                raise ValueError(f"Evaluation settings differ from the run being resumed.\n  saved   : {b}\n  notebook: {a}")
        if candidates:
            have = {c.key() for c in e.candidates}
            new = [c for c in candidates if c.key() not in have]
            if new:
                e.config["candidates"] += [c.to_dict() for c in new]
                e.candidates += list(new)
                write_json(folder / "evaluation_config.json", e.config)
                print(f"[evaluation] appended {len(new)} new candidate(s) from the notebook grid")
        done = sum(e.is_done(c, s) for c in range(len(e.candidates)) for s in e.split_ids)
        print(f"[evaluation] resuming {folder.name}: {done}/{len(e.candidates) * len(e.split_ids)} "
              "(candidate, fold) fits done")
        return e

    # ------------------------------------------------------------------
    def _row_features(self, hp: HyperParams):
        key = json.dumps({"clip_eps": hp.clip_eps, "pin_eps": hp.pin_eps})
        if key not in self._rf_cache:
            self._rf_cache = {key: candidate_frame(self.data, self.cols, hp.feature_settings())}
        return self._rf_cache[key]

    def _test_mask(self, split: int) -> np.ndarray:
        if self.ev.evaluation == "holdout":
            return self.data["_hold"].to_numpy()
        return (self.data["_fold"] == split).to_numpy()

    def _preselect(self, c: int, hp: HyperParams, RF) -> HyperParams:
        """nest_feature_choice=False: choose features once on the fitting rows and use them in every fold."""
        if not hp.nest_feature_choice and (hp.features_agree is None or hp.features_disagree is None):
            path = self.folder / "predictions" / f"candidate_{c:03d}" / "selection.json"
            if path.is_file():
                sel = json.loads(path.read_text())
            else:
                from .features import cross_fit_history

                fit = self.data.loc[~self.data["_hold"]]
                F = RF.loc[fit.index].join(cross_fit_history(fit, fit["_fold"], self.cols, hp.feature_settings()))
                has_A, has_D = self.config["regimes_fitted"]["agree"], self.config["regimes_fitted"]["disagree"]
                entry = choose_and_fit(fit, F, hp, has_A, has_D, random_state=self.ev.random_state, verbose=True)
                sel = {"agree": entry["model_A"].features if entry["model_A"] else None,
                       "disagree": entry["model_D"].features if entry["model_D"] else None}
                path.parent.mkdir(parents=True, exist_ok=True)
                write_json(path, sel)
            hp = HyperParams.from_dict({**hp.to_dict(),
                                        "features_agree": hp.features_agree or sel["agree"],
                                        "features_disagree": hp.features_disagree or sel["disagree"]})
        return hp

    def run(self, tracker=None, n_jobs: int = -1, verbose: bool = True) -> pd.DataFrame:
        """Fit/score every outstanding (candidate, fold); returns results(). Safe to interrupt and rerun."""
        has_A, has_D = self.config["regimes_fitted"]["agree"], self.config["regimes_fitted"]["disagree"]
        total = len(self.candidates) * len(self.split_ids)
        done = sum(self.is_done(c, s) for c in range(len(self.candidates)) for s in self.split_ids)
        for c, hp0 in enumerate(self.candidates):
            if all(self.is_done(c, s) for s in self.split_ids):
                continue
            settings = hp0.feature_settings()
            RF, impute = self._row_features(hp0)
            hp = self._preselect(c, hp0, RF)
            for split in self.split_ids:
                if self.is_done(c, split):
                    continue
                t0 = time.time()
                test_mask = self._test_mask(split)
                train, test = self.data.loc[~test_mask], self.data.loc[test_mask]
                F_train, F_test = fold_features(train, test, RF, self.cols, settings)
                entry = choose_and_fit(train, F_train, hp, has_A, has_D, random_state=self.ev.random_state,
                                       n_jobs=n_jobs, verbose=False)
                out = decide(test, F_test, entry["model_A"], entry["model_D"], self.cols)
                out.insert(0, ROW_COL, test[ROW_COL].to_numpy())
                out.insert(1, self.split_col, split)
                info = {"fold": split, "agree": None, "disagree": None}
                for tag, key in (("A", "agree"), ("D", "disagree")):
                    m = entry["model_" + tag]
                    if m is not None:
                        info[key] = {"features": m.features, "coefficients": m.coefficient_dict()}
                        if entry["steps_" + tag] is not None:
                            info[key]["steps"] = entry["steps_" + tag].to_dict(orient="records")
                path = self._pred_path(c, split)
                path.parent.mkdir(parents=True, exist_ok=True)
                write_json(path.with_suffix(".json"), info)
                _atomic_parquet(out.reset_index(drop=True), path)       # written last: marks it done
                done += 1
                h = out.join(test[["agree"]]).assign(
                    final_correct=(out["final_pred"].astype(str) == test[self.cols["actual"]].astype(str)).astype(int))
                m = _metrics(h)
                print(f"  [{done}/{total}] candidate {c} fold {split}: accuracy {m['accuracy']:.4f}  "
                      f"log loss {m['log_loss']:.4f}  choice accuracy {m['choice_accuracy']:.4f}  "
                      f"agree {info['agree']['features'] if info['agree'] else None}  "
                      f"disagree {info['disagree']['features'] if info['disagree'] else None}  "
                      f"({time.time() - t0:.0f}s)")
                del F_train, F_test, entry, out
                gc.collect()
        results = self.results(refresh=True)
        if tracker is not None:
            self._log(tracker, results)
        return results

    # ------------------------------------------------------------------
    def _scored(self, cand: int, splits: Optional[Sequence[int]] = None) -> pd.DataFrame:
        parts = [pd.read_parquet(self._pred_path(cand, s)) for s in (splits or self.split_ids)
                 if self.is_done(cand, s)]
        if not parts:
            return pd.DataFrame()
        out = pd.concat(parts, ignore_index=True)
        d = self.data.set_index(ROW_COL)
        out = out.join(d[["agree", "nb_correct", "nn_correct", "outcome", "_fold", self.cols["actual"]]], on=ROW_COL)
        out["final_correct"] = (out["final_pred"].astype(str) == out[self.cols["actual"]].astype(str)).astype(int)
        return out

    def split_metrics(self) -> pd.DataFrame:
        rows = []
        for c in range(len(self.candidates)):
            for s in self.split_ids:
                if self.is_done(c, s):
                    rows.append({"candidate": c, "fold": s, **_metrics(self._scored(c, [s]))})
        return pd.DataFrame(rows)

    def results(self, refresh: bool = False) -> pd.DataFrame:
        path = self.folder / "results.csv"
        if path.is_file() and not refresh:
            return pd.read_csv(path).set_index("candidate")
        sm = self.split_metrics()
        sm.to_csv(self.folder / "split_metrics.csv", index=False)
        params = pd.DataFrame([{k: (str(tuple(v)) if isinstance(v, list) else v) for k, v in hp.to_dict().items()}
                               for hp in self.candidates])
        params.index.name = "candidate"
        rows = {}
        for c in range(len(self.candidates)):
            h = self._scored(c)
            if len(h):
                s = sm[sm["candidate"] == c]
                rows[c] = {**_metrics(h), "log_loss std": s["log_loss"].std(ddof=1),
                           "accuracy std": s["accuracy"].std(ddof=1), "splits_done": len(s)}
        out = params.join(pd.DataFrame(rows).T, how="left")
        out["complete"] = out.get("splits_done", pd.Series(0, index=out.index)).fillna(0).astype(int) == len(self.split_ids)
        out.to_csv(path)
        return out

    def best(self, metric: str = "log_loss") -> Tuple[int, HyperParams, pd.Series]:
        res = self.results(refresh=True)
        res = res[res["complete"].fillna(False).astype(bool)]
        if res.empty:
            raise RuntimeError("No candidate has finished every fold yet")
        if metric not in res.columns:
            raise KeyError(f"SELECTION_METRIC {metric!r} not in {list(res.columns)}")
        vals = res[metric].astype(float)
        cid = int(vals.idxmin() if metric in LOWER_IS_BETTER else vals.idxmax())
        return cid, self.candidates[cid], res.loc[cid]

    def scored_rows(self, cand: int) -> pd.DataFrame:
        """H: every evaluated row with the ensemble's out-of-sample columns, labels and features
        needed by the checks (lo_nb / lo_nn)."""
        sc = self._scored(cand).drop(columns=["agree", "nb_correct", "nn_correct", "outcome", "_fold",
                                              self.cols["actual"]])
        sc = sc.drop(columns=[c for c in sc.columns if c in self.data.columns and c != ROW_COL])
        H = self.data.join(sc.set_index(ROW_COL), on=ROW_COL, how="inner")
        RF, _ = self._row_features(self.candidates[cand])
        H["lo_nb"], H["lo_nn"] = RF.loc[H.index, "lo_nb"], RF.loc[H.index, "lo_nn"]
        H["final_correct"] = (H["final_pred"].astype(str) == H[self.cols["actual"]].astype(str)).astype(int)
        return H

    def baseline_data(self, cand: int) -> pd.DataFrame:
        """Every evaluated row with the two log-odds (for checks.baselines)."""
        RF, _ = self._row_features(self.candidates[cand])
        return self.data.assign(lo_nb=RF["lo_nb"], lo_nn=RF["lo_nn"])

    def fold_models(self, cand: int) -> List[Dict[str, Any]]:
        out = []
        for s in self.split_ids:
            p = self._pred_path(cand, s).with_suffix(".json")
            if p.is_file():
                out.append(json.loads(p.read_text()))
        return out

    def prediction_table(self, cand: int) -> pd.DataFrame:
        """Out-of-sample ensemble predictions in the output format (see predict.py)."""
        from .predict import output_table

        H = self.scored_rows(cand)
        return output_table(H, H, self.cols, self.level_columns, self.name_columns, self.id_col,
                            labelled=True, fold_col=self.split_col if "fold" in H.columns else None)

    def export(self, cand: int, folder: Optional[Path] = None) -> Path:
        folder = Path(folder or self.folder / "best")
        folder.mkdir(parents=True, exist_ok=True)
        table = self.prediction_table(cand)
        out = folder / ("oof_predictions.csv" if self.ev.evaluation == "folds" else "holdout_predictions.csv")
        table.to_csv(out, index=False)
        write_json(out.with_suffix(".json"), {
            "model": "ensemble", "evaluation": self.folder.name, "candidate": cand, "n_rows": int(len(table)),
            "eval": self.ev.to_dict(), "hyperparameters": self.candidates[cand].to_dict(),
            "input": self.config.get("input"),
        })
        print(f"[export] {len(table):,} rows -> {out}")
        return out

    def _log(self, tracker, results: pd.DataFrame) -> None:
        tracker.log_params({"eval": self.ev.to_dict(), "grid_search": self.grid_search,
                            "n_candidates": len(self.candidates), "evaluation_folder": self.folder.name})
        tracker.log_table(results.reset_index(), "results.csv")
        metric_cols = ["accuracy", "log_loss", "brier", "ece", "choice_accuracy", "agree_log_loss",
                       "disagree_log_loss"]
        sm = self.split_metrics()
        for c, hp in enumerate(self.candidates):
            with tracker.child(f"candidate_{c:03d}"):
                tracker.log_params(hp.to_dict())
                if c in results.index:
                    tracker.log_metrics({k: results.loc[c, k] for k in metric_cols if k in results.columns})
                for _, r in sm[sm["candidate"] == c].iterrows():
                    tracker.log_metrics({k: r[k] for k in metric_cols if k in sm.columns},
                                        step=int(r["fold"]), prefix="fold ")

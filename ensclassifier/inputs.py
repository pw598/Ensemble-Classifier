"""Joining the NB and NN prediction files into the ensemble's input.

Both repos write the same prediction table (see their predict.py):

    ID, ..., [fold], [Actual <level> ...], Predicted <level> ..., [Predicted <name> ...],
    L1..L4 Confidence, L1..L4 Margin, n_tokens, n_known, oov_rate, [text columns]

labelled   = the out-of-fold files  (outputs/evaluation_<ts>/best/oof_predictions.csv)
unlabelled = batch predictions      (outputs/predictions_<ts>/predictions_<ts>.csv)

The joined file keeps one copy of the identifiers, fold and actual labels, and
each model's own columns with an "NB " / "NN " prefix:

    ID, [fold], [Actual Level 1-4 ID],
    NB Predicted Level 1-4 ID, NN Predicted Level 1-4 ID, [NB/NN Predicted Level 1-4 Name],
    NB L1-L4 Confidence, NN L1-L4 Confidence, NB L1-L4 Margin, NN L1-L4 Margin,
    NB n_tokens, NN n_tokens, NB n_known, NN n_known, NB oov_rate, NN oov_rate,
    [carried columns, e.g. Vallen ID, FullDesc, CleanDesc - taken from the NB file]
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import paths
from .data import PreparedInput

MODEL_COLUMN = re.compile(r"^(Predicted .+|L\d+ Confidence|L\d+ Margin|n_tokens|n_known|oov_rate)$")


NUMERIC_COLUMN = re.compile(r"^((NB|NN) )?(L\d+ Confidence|L\d+ Margin|n_tokens|n_known|oov_rate|fold|p_.+)$")


def _text_col(c: str, id_col: str) -> bool:
    """Everything except the models' numbers is read as text (IDs keep their leading zeros)."""
    return c == id_col or not NUMERIC_COLUMN.match(c)


def read_predictions(path, id_col: str = "ID", delimiter: str = ",") -> pd.DataFrame:
    """A prediction file; identifiers and categories as text, everything else as read."""
    path = paths.resolve(path)
    header = pd.read_csv(path, sep=delimiter, nrows=0).columns
    text = {c: str for c in header if _text_col(c, id_col)}
    df = pd.read_csv(path, sep=delimiter, dtype=text, keep_default_na=False,
                     na_values={c: [""] for c in header if c not in text})
    for c in df.columns:                      # a blank true label means "no label", not category ""
        if c.startswith("Actual "):
            df[c] = df[c].replace("", np.nan)
    return df


def read_joined(path, delimiter: str = "|", id_col: str = "ID") -> pd.DataFrame:
    return read_predictions(path, id_col=id_col, delimiter=delimiter)


def read_sidecar(path) -> Optional[Dict[str, Any]]:
    """The JSON written next to a prediction file: <stem>.json (out-of-fold files) or, for
    predictions_<ts>.csv (batch predictions), metadata_<ts>.json in the same folder. Only the
    file belonging to this prediction file is used - never another run's JSON from the folder."""
    path = paths.resolve(path)
    cands = [path.with_suffix(".json")]
    m = re.fullmatch(r"predictions_(.+)", path.stem)
    if m:
        cands.append(path.with_name(f"metadata_{m.group(1)}.json"))
    for cand in cands:
        if cand.is_file():
            return json.loads(cand.read_text(encoding="utf-8"))
    return None


FOLD_KEYS = ("n_folds", "fold_seed", "fold_key_col", "fold_method", "sample_frac", "sample_seed")


def check_folds(nb_meta: Optional[Dict], nn_meta: Optional[Dict], strict: bool = False) -> List[str]:
    """Compare the fold settings in the two out-of-fold files' sidecars. Returns notes; with
    strict=True a difference raises instead (CHECK_FOLD_MATCH in the notebooks)."""
    notes = []
    if nb_meta is None or nn_meta is None:
        notes.append("a fold sidecar (.json) is missing; fold settings were not compared")
        print("note:", notes[-1])
        return notes
    diff = {k: (nb_meta.get(k), nn_meta.get(k)) for k in FOLD_KEYS if nb_meta.get(k) != nn_meta.get(k)}
    if diff:
        msg = f"the NB and NN out-of-fold files were made with different fold settings (NB, NN): {diff}"
        if strict:
            raise ValueError(msg[0].upper() + msg[1:] + ". Rerun one of the evaluations with matching settings, "
                             "or set CHECK_FOLD_MATCH = False to use the NB file's folds.")
        notes.append(msg + "; the NB file's folds are used")
        print("warning:", notes[-1])
    return notes


def fold_crosstab(nb_fold, nn_fold) -> pd.DataFrame:
    """Rows per (NB fold, NN fold). One non-zero cell per row and column = the same folds under
    different numbers; counts spread across a row = genuinely different folds."""
    return pd.crosstab(pd.Series(np.asarray(nb_fold), name="NB fold"), pd.Series(np.asarray(nn_fold), name="NN fold"))


def build_input(nb: pd.DataFrame, nn: pd.DataFrame, level_columns: Sequence[str], labelled: bool,
                id_col: str = "ID", carry_cols: Sequence[str] = (), fold_col: str = "fold",
                verbose: bool = True, check_fold_match: bool = False) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Join the two prediction tables on id_col (inner join) and report what happened.

    Labelled files: the ensemble uses the NB file's fold column. check_fold_match=True raises
    if any joined item is in a different fold in the NN file; False (default) only reports it.
    Both files hold out-of-fold predictions either way, so the ensemble's inputs stay honest;
    matching folds only make the base models' and the ensemble's splits line up exactly."""
    levels = list(level_columns)
    L = len(levels)
    need = [id_col] + [f"Predicted {c}" for c in levels] + [f"L{d} Confidence" for d in range(1, L + 1)]
    if labelled:
        need += [fold_col] + [f"Actual {c}" for c in levels]
    for name, frame in (("NB", nb), ("NN", nn)):
        missing = [c for c in need if c not in frame.columns]
        if missing:
            raise KeyError(f"The {name} file is missing {missing}. Columns: {list(frame.columns)}")

    report: Dict[str, Any] = {"nb_rows": int(len(nb)), "nn_rows": int(len(nn))}
    for name, frame in (("nb", nb), ("nn", nn)):
        dup = frame[id_col].duplicated()
        report[f"{name}_duplicate_ids_dropped"] = int(dup.sum())
    nb = nb.loc[~nb[id_col].duplicated()].copy()
    nn = nn.loc[~nn[id_col].duplicated()].copy()
    for frame in (nb, nn):                    # join on the identifier as text, without stray spaces
        frame[id_col] = frame[id_col].astype(str).str.strip()

    def side(frame: pd.DataFrame, tag: str) -> pd.DataFrame:
        cols = [c for c in frame.columns if MODEL_COLUMN.match(c)]
        return frame[[id_col] + cols].rename(columns={c: f"{tag} {c}" for c in cols})

    base_cols = [id_col] + ([fold_col] + [f"Actual {c}" for c in levels] if labelled else [])
    carry = [c for c in carry_cols if c in nb.columns and c not in base_cols]
    left = nb[base_cols + carry]
    joined = left.merge(side(nb, "NB"), on=id_col).merge(side(nn, "NN"), on=id_col)
    if labelled:
        other = nn[[id_col, fold_col] + [f"Actual {c}" for c in levels]].rename(
            columns={fold_col: "_nn_fold", **{f"Actual {c}": f"_nn_actual {c}" for c in levels}})
        joined = joined.merge(other, on=id_col)
    report["only_in_nb"] = int((~nb[id_col].isin(nn[id_col])).sum())
    report["only_in_nn"] = int((~nn[id_col].isin(nb[id_col])).sum())
    report["joined_rows"] = int(len(joined))

    if labelled:
        f_nb, f_nn = pd.to_numeric(joined[fold_col], errors="coerce"), pd.to_numeric(joined["_nn_fold"], errors="coerce")
        bad_fold = ~(f_nb == f_nn)
        report["fold_mismatch_rows"] = int(bad_fold.sum())
        if bad_fold.any():
            tab = fold_crosstab(f_nb, f_nn)
            msg = (f"{int(bad_fold.sum()):,} of {len(joined):,} joined rows are in a different fold in the NN file "
                   f"than in the NB file. Rows per (NB fold, NN fold):\n{tab.to_string()}")
            if check_fold_match:
                raise ValueError(msg + "\nThe out-of-fold files were not made with the same folds "
                                 "(set CHECK_FOLD_MATCH = False to use the NB file's folds).")
            print("warning:", msg, "\nThe NB file's folds are used.")
        top = levels[-1]
        diff = joined[f"Actual {top}"].astype(str) != joined[f"_nn_actual {top}"].astype(str)
        report["actual_label_mismatch_dropped"] = int(diff.sum())
        if diff.mean() > 0.01:
            raise ValueError(f"{diff.mean():.1%} of rows have different actual labels in the two files "
                             "(more than 1%): were they made from the same labelled data?")
        joined = joined.loc[~diff].drop(columns=["_nn_fold"] + [f"_nn_actual {c}" for c in levels])
        joined[fold_col] = joined[fold_col].astype(int)

    top = levels[-1]
    blank = np.zeros(len(joined), dtype=bool)
    for tag in ("NB", "NN"):
        p = joined[f"{tag} Predicted {top}"].astype(str).str.strip()
        blank |= p.isin(["", "None", "nan"]).to_numpy()
        blank |= joined[f"{tag} L{L} Confidence"].isna().to_numpy()
    report["blank_prediction_dropped"] = int(blank.sum())
    joined = joined.loc[~blank].reset_index(drop=True)

    for tag in ("NB", "NN"):
        conf = pd.to_numeric(joined[f"{tag} L{L} Confidence"], errors="coerce")
        if ((conf < 0) | (conf > 1)).any():
            raise ValueError(f"{tag} confidences outside 0-1")
        report[f"{tag.lower()}_conf_median"] = float(conf.median()) if len(conf) else float("nan")
    agree = joined[f"NB Predicted {top}"].astype(str) == joined[f"NN Predicted {top}"].astype(str)
    report["rows"] = int(len(joined))
    report["agreement_rate"] = float(agree.mean()) if len(joined) else float("nan")
    if labelled and len(joined):
        act = joined[f"Actual {top}"].astype(str)
        nb_ok = joined[f"NB Predicted {top}"].astype(str) == act
        nn_ok = joined[f"NN Predicted {top}"].astype(str) == act
        report.update({
            "nb_accuracy": float(nb_ok.mean()), "nn_accuracy": float(nn_ok.mean()),
            "accuracy_when_agree": float(nb_ok[agree].mean()) if agree.any() else float("nan"),
            "disagree_nb_right": float(nb_ok[~agree].mean()) if (~agree).any() else float("nan"),
            "disagree_nn_right": float(nn_ok[~agree].mean()) if (~agree).any() else float("nan"),
            "ceiling_either_right": float((nb_ok | nn_ok).mean()),
        })
    if verbose:
        for k, v in report.items():
            print(f"{k:<34}{v:>12,.4f}" if isinstance(v, float) else f"{k:<34}{v:>12,}")
    return joined, report


def prepare_input(nb_file, nn_file, level_columns: Sequence[str], labelled: bool, id_col: str = "ID",
                  carry_cols: Sequence[str] = (), blacklist_file=None, blacklist_col: str = "ID",
                  blacklist_has_header: bool = True, verbose: bool = False,
                  check_fold_match: bool = False) -> PreparedInput:
    """Read both files, check folds (labelled), join, apply the blacklist: one call."""
    from .data import apply_blacklist, read_blacklist

    nb = read_predictions(nb_file, id_col=id_col)
    nn = read_predictions(nn_file, id_col=id_col)
    nb_meta, nn_meta = read_sidecar(nb_file), read_sidecar(nn_file)
    notes = check_folds(nb_meta, nn_meta, strict=check_fold_match) if labelled else []
    df, report = build_input(nb, nn, level_columns, labelled, id_col=id_col, carry_cols=carry_cols,
                             verbose=verbose, check_fold_match=check_fold_match)
    if blacklist_file is not None:
        items = read_blacklist(blacklist_file, has_header=blacklist_has_header)
        df, n = apply_blacklist(df, items, blacklist_col)
        report["blacklisted_dropped"] = n
        report["rows"] = int(len(df))
    meta = {
        "created": paths.timestamp(),
        "mode": "labelled" if labelled else "unlabelled",
        "nb_file": str(paths.resolve(nb_file)), "nn_file": str(paths.resolve(nn_file)),
        "nb_sidecar": nb_meta, "nn_sidecar": nn_meta, "notes": notes,
        "level_columns": list(level_columns), "id_col": id_col,
        "blacklist_file": str(paths.resolve(blacklist_file)) if blacklist_file else None,
        "blacklist_col": blacklist_col,
        "check_fold_match": bool(check_fold_match),
        "report": report,
    }
    print_headline(report)
    return PreparedInput(df=df, metadata=meta)


def print_headline(report: Dict[str, Any]) -> None:
    keys = ["nb_rows", "nn_rows", "joined_rows", "blacklisted_dropped", "rows", "agreement_rate",
            "nb_accuracy", "nn_accuracy", "ceiling_either_right"]
    for k in keys:
        if k in report:
            v = report[k]
            print(f"{k:<24}{v:>12,.4f}" if isinstance(v, float) else f"{k:<24}{v:>12,}")

"""Small data helpers: blacklist, JSON, and saving/loading the joined input (data/<ts>/).

read_blacklist / apply_blacklist / write_json behave exactly as in the NB and
NN repos' data.py.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from . import paths

DEFAULT_DELIMITER = "|"
NA_VALUES = ["", "NULL", "null", "None", "nan", "NaN", "<NA>"]


def read_blacklist(path, has_header: bool = True) -> List[str]:
    """One-column .txt/.csv of item identifiers to exclude (first column is used)."""
    path = paths.resolve(path)
    with open(path, "r", encoding="utf-8-sig") as fh:
        lines = [ln.rstrip("\r\n") for ln in fh]
    if has_header and lines:
        lines = lines[1:]
    values = set()
    for ln in lines:
        v = ln.split(",")[0] if path.suffix.lower() == ".csv" else ln
        v = v.strip().strip('"').strip()
        if v:
            values.add(v)
    return sorted(values)


def apply_blacklist(df: pd.DataFrame, items: Sequence[str], column: str) -> Tuple[pd.DataFrame, int]:
    if column not in df.columns:
        raise KeyError(f"BLACKLIST_COL {column!r} not in data columns {list(df.columns)}")
    mask = df[column].astype(str).str.strip().isin(set(items))
    return df.loc[~mask].reset_index(drop=True), int(mask.sum())


def write_json(path: Path, obj: Any) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")


def _json_default(o):
    import numpy as np

    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


@dataclass
class PreparedInput:
    df: pd.DataFrame                       # the joined NB + NN predictions
    metadata: Dict[str, Any] = field(default_factory=dict)


def save_input(folder: Path, ts: str, prepared: PreparedInput, delimiter: str = DEFAULT_DELIMITER) -> Dict[str, Path]:
    """Write ensemble_input_<ts>.txt and metadata_<ts>.json into data/<ts>/."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = {"input": folder / f"ensemble_input_{ts}.txt", "metadata": folder / f"metadata_{ts}.json"}
    prepared.df.to_csv(out["input"], sep=delimiter, index=False)
    meta = dict(prepared.metadata)
    meta["files"] = {k: v.name for k, v in out.items()}
    meta["delimiter"] = delimiter
    write_json(out["metadata"], meta)
    return out


def latest_input_folder() -> Path:
    folders = sorted(p for p in paths.DATA_DIR.iterdir()
                     if p.is_dir() and p.name[:8].isdigit()) if paths.DATA_DIR.is_dir() else []
    if not folders:
        raise FileNotFoundError(f"No input folders in {paths.DATA_DIR}")
    return folders[-1]


def load_input(name: Optional[str] = "latest") -> PreparedInput:
    """An input written by notebook 01 (folder name, timestamp, path or 'latest')."""
    from .inputs import read_joined

    if name is None or str(name).lower() == "latest":
        folder = latest_input_folder()
    else:
        folder = paths.find_folder(name, paths.DATA_DIR, prefix="")
    metas = sorted(folder.glob("metadata_*.json"))
    if not metas:
        raise FileNotFoundError(f"No metadata_*.json in {folder}")
    meta = json.loads(metas[-1].read_text())
    df = read_joined(folder / meta["files"]["input"], meta.get("delimiter", DEFAULT_DELIMITER))
    meta["loaded_from"] = str(folder)
    return PreparedInput(df=df, metadata=meta)


def print_summary(counts: Dict[str, Any]) -> None:
    for k, v in counts.items():
        if isinstance(v, float):
            print(f"{k:<34}{v:>12.4f}")
        elif isinstance(v, int):
            print(f"{k:<34}{v:>12,}")

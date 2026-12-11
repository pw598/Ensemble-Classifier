"""Saving and loading trained ensembles (models/model_<ts>/).

    coefficients.json        the model: columns, feature settings, imputation values,
                             category-history lookup tables, and per regime the
                             features, coefficients and fitted feature ranges
                             (same 'with-features' format as the old repo's
                             ensemble_coefficients_with_features.json)
    hyperparameters.json     every hyperparameter
    training_data.json       the input files, both models' sidecars, row counts
    selection_<regime>.csv   the forward-selection steps (when features were searched)
    coefficients_<regime>.csv  coefficient table (with standard errors when available)
    features.csv             the chosen features and what each one is
    manifest.json            fingerprint, sizes, versions, file list
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from . import __version__, paths
from .data import write_json
from .features import feature_info


def _fingerprint(model: Dict[str, Any]) -> str:
    payload = json.dumps({k: model.get(k) for k in ("agree", "disagree", "settings", "columns")},
                         sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _versions() -> Dict[str, str]:
    import numpy
    import sklearn

    out = {"ensclassifier": __version__, "scikit-learn": sklearn.__version__, "numpy": numpy.__version__,
           "pandas": pd.__version__}
    try:
        import statsmodels

        out["statsmodels"] = statsmodels.__version__
    except ImportError:
        pass
    return out


def save_model(folder: Path, model: Dict[str, Any], hp, report: Dict[str, Any],
               training_metadata: Dict[str, Any], notes: str = "") -> Dict[str, Path]:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    files: Dict[str, Path] = {}
    files["coefficients"] = folder / "coefficients.json"
    files["coefficients"].write_text(json.dumps(model, indent=1, default=str), encoding="utf-8")
    files["hyperparameters"] = folder / "hyperparameters.json"
    write_json(files["hyperparameters"], hp.to_dict())
    files["training_data"] = folder / "training_data.json"
    write_json(files["training_data"], training_metadata)
    for regime in ("agree", "disagree"):
        steps = report.get(f"steps_{regime}")
        if steps is not None:
            files[f"selection_{regime}"] = folder / f"selection_{regime}.csv"
            steps.to_csv(files[f"selection_{regime}"], index=False)
        tab = report.get("tables", {}).get(regime)
        if tab is not None:
            files[f"coefficients_{regime}"] = folder / f"coefficients_{regime}.csv"
            tab.to_csv(files[f"coefficients_{regime}"])
    rows = []
    for regime in ("agree", "disagree"):
        part = model.get(regime) or {}
        for f in part.get("features", []):
            rows.append({"regime": regime, "feature": f, "group": feature_info(f)[0], "what it is": feature_info(f)[1]})
    files["features"] = folder / "features.csv"
    pd.DataFrame(rows).to_csv(files["features"], index=False)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "folder": folder.name,
        "model": "ensemble",
        "fingerprint": _fingerprint(model),
        "level_columns": model["columns"]["levels"],
        "features_agree": (model.get("agree") or {}).get("features"),
        "features_disagree": (model.get("disagree") or {}).get("features"),
        "n_rows": model.get("n_rows"), "n_agree": model.get("n_agree"), "n_disagree": model.get("n_disagree"),
        "hyperparameters": hp.to_dict(),
        "versions": _versions(),
        "notes": notes,
    }
    files["manifest"] = folder / "manifest.json"
    manifest["files"] = {k: v.name for k, v in files.items()}
    write_json(files["manifest"], manifest)
    return files


@dataclass
class LoadedModel:
    folder: Path
    model: Dict[str, Any]
    manifest: Dict[str, Any]
    training_metadata: Dict[str, Any]


def latest_model_dir() -> Path:
    return paths.find_folder("latest", paths.MODELS_DIR, prefix="model_")


def load_model(name: Optional[str] = None, verify: bool = True) -> LoadedModel:
    """Load models/model_<ts>/ (None or 'latest' = most recent)."""
    folder = paths.find_folder(name, paths.MODELS_DIR, prefix="model_")
    manifest = json.loads((folder / "manifest.json").read_text())
    model = json.loads((folder / "coefficients.json").read_text())
    if model.get("format") != "with-features":
        raise ValueError(f"{folder}/coefficients.json is not a 'with-features' ensemble model")
    if verify and _fingerprint(model) != manifest["fingerprint"]:
        raise ValueError(f"Model in {folder} does not match its manifest fingerprint")
    tmeta_path = folder / "training_data.json"
    tmeta = json.loads(tmeta_path.read_text()) if tmeta_path.is_file() else {}
    return LoadedModel(folder, model, manifest, tmeta)

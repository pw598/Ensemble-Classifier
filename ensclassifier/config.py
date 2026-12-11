"""Settings of the ensemble method, grid expansion and evaluation settings.

The ensemble's "hyperparameters" are the settings of the feature selection and
of the feature construction. As in the NB and NN repos, every notebook spells
them all out; the defaults below exist only so the classes can be built in tests.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, List, Optional, Sequence, Tuple

_TUPLE_FIELDS = ("exclude_features", "features_agree", "features_disagree")


@dataclass
class HyperParams:
    # --- feature selection (per regime) ------------------------------------
    min_gain: float = 0.01               # add a feature only if it lowers CV log loss by at least this share
    min_folds_better: float = 0.8        # ...and does so in at least this share of the folds
    max_added: int = 8                   # at most this many features added per regime
    exclude_features: Tuple[str, ...] = ()   # candidates never considered
    features_agree: Optional[Tuple[str, ...]] = None     # fixed list instead of searching (None = search)
    features_disagree: Optional[Tuple[str, ...]] = None  # fixed list instead of searching (None = search)
    nest_feature_choice: bool = True     # repeat the search inside each evaluation fold (honest, slower)
    selection_max_rows: int = 200_000    # features are chosen on a random sample of this many rows
    # --- feature construction (saved with the model) -----------------------
    smoothing: float = 20.0              # pseudo-count pulling category-history rates towards the overall rate
    pin_eps: float = 1e-4                # a confidence >= 1 - pin_eps counts as "pinned" at the ceiling
    clip_eps: float = 1e-6               # confidences are clipped to [clip_eps, 1 - clip_eps] before log-odds
    spline_knots: int = 0                # knots per log-odds for spline terms (0 = straight lines only; >= 3 to use)

    def __post_init__(self):
        for f in _TUPLE_FIELDS:
            v = getattr(self, f)
            if isinstance(v, list):
                setattr(self, f, tuple(v))
        self.validate()

    def validate(self) -> None:
        if not 0 <= self.min_gain < 1:
            raise ValueError("min_gain must be in [0, 1)")
        if not 0 < self.min_folds_better <= 1:
            raise ValueError("min_folds_better must be in (0, 1]")
        if self.max_added < 0:
            raise ValueError("max_added must be >= 0")
        if self.smoothing < 0 or not 0 < self.pin_eps < 0.5 or not 0 < self.clip_eps < 0.01:
            raise ValueError("invalid smoothing / pin_eps / clip_eps")
        if self.spline_knots < 0 or self.spline_knots in (1, 2) or self.spline_knots > 10:
            raise ValueError("spline_knots must be 0 (off) or between 3 and 10")
        for name in ("features_agree", "features_disagree"):
            v = getattr(self, name)
            if v is not None and not {"lo_nb", "lo_nn"} <= set(v):
                raise ValueError(f"{name} must include the base features 'lo_nb' and 'lo_nn'")

    def feature_settings(self) -> Dict[str, float]:
        """What build_features needs (stored in the saved model as 'settings')."""
        return {"clip_eps": self.clip_eps, "pin_eps": self.pin_eps, "smoothing": self.smoothing}

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        for f in _TUPLE_FIELDS:
            if d[f] is not None:
                d[f] = list(d[f])
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "HyperParams":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})

    def key(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)


def _as_list(value: Any) -> List[Any]:
    return list(value) if isinstance(value, list) else [value]


def expand_grid(spec: Dict[str, Any], grid_search: bool) -> List[HyperParams]:
    """The notebook's HYPERPARAMETERS dict -> candidate HyperParams (as in the NB/NN repos).

    Lists are grids; tuples are single values (e.g. exclude_features=("nb_margin",)).
    """
    known = {f.name for f in fields(HyperParams)}
    unknown = set(spec) - known
    if unknown:
        raise KeyError(f"Unknown hyperparameter(s): {sorted(unknown)}. Valid: {sorted(known)}")
    missing = known - set(spec)
    if missing:
        raise KeyError(f"Hyperparameter(s) not specified: {sorted(missing)}. "
                       "Every hyperparameter must be set explicitly in the notebook.")
    for key in _TUPLE_FIELDS:
        v = spec.get(key)
        if isinstance(v, list) and v and all(isinstance(x, str) for x in v):
            raise ValueError(f"{key}={v} looks like one list of feature names written as a list. "
                             f"Write it as a tuple, e.g. {tuple(v)}, or as a list of tuples to search.")
    lists = {k: _as_list(v) for k, v in spec.items()}
    if not grid_search:
        multi = {k for k, v in lists.items() if len(v) != 1}
        if multi:
            raise ValueError("GRID_SEARCH = False, so every hyperparameter must be a scalar or a "
                             f"single-element list. These have several values: {sorted(multi)}")
    keys = list(lists)
    seen, out = set(), []
    for combo in itertools.product(*(lists[k] for k in keys)):
        hp = HyperParams(**dict(zip(keys, combo)))
        if hp.key() not in seen:
            seen.add(hp.key())
            out.append(hp)
    return out


@dataclass
class EvalSettings:
    """How notebook 02 checks the ensemble on rows its models did not learn from."""

    evaluation: str = "folds"       # "folds": the out-of-fold files' own folds | "holdout": one random hold-out
    fold_col: str = "fold"
    holdout_frac: float = 0.30      # "holdout" only
    n_folds: int = 5                # "holdout" only: folds used for the feature-selection CV
    random_state: int = 42
    min_regime_rows: int = 100      # a regime with fewer rows (or a missing outcome) is not fitted
    n_bins: int = 10                # reliability bins, agreement / all items
    n_bins_dis: int = 6             # reliability bins, disagreement items

    def __post_init__(self):
        if self.evaluation not in ("folds", "holdout"):
            raise ValueError("evaluation must be 'folds' or 'holdout'")
        if not 0 < self.holdout_frac < 1:
            raise ValueError("holdout_frac must be between 0 and 1")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def params_table(candidates: Sequence[HyperParams]):
    import pandas as pd

    rows = []
    for i, hp in enumerate(candidates):
        d = hp.to_dict()
        for f in _TUPLE_FIELDS:
            if d[f] is not None:
                d[f] = tuple(d[f])
        rows.append({"candidate": i, **d})
    return pd.DataFrame(rows).set_index("candidate")

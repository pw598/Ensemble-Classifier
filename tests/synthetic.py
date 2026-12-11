"""Synthetic NB / NN prediction files in the format the NB and NN repos write
(adapted from the old calibration notebook's make_synthetic): a four-level
hierarchy, NB under-confident, NN over-confident, disagreements, and some
signal the two confidences do not carry (hard categories, unreadable text).
Used by the tests; also handy for trying the notebooks without real files.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

LEVELS = ["Level 1 ID", "Level 2 ID", "Level 3 ID", "Level 4 ID"]


def _expit(z):
    return 1 / (1 + np.exp(-z))


def make_files(folder, n=4000, seed=0, labelled=True, n_folds=5):
    """Writes nb.csv, nn.csv (+ .json sidecars) into folder; returns their paths."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    r = np.random.default_rng(seed)
    n_cats = 48
    cat = np.arange(n_cats)
    path = {4: cat, 3: cat // 3, 2: cat // 12, 1: cat // 24}
    label = lambda d, i: f"L{d}-{int(i):03d}"
    cat_ease = np.random.default_rng(1234).normal(0, 0.9, n_cats)
    actual = r.integers(0, n_cats, n)
    d = r.normal(0, 1, n)
    oov_nb = r.beta(1.5, 5, n)
    oov_nn = np.clip(oov_nb + r.normal(0, 0.08, n), 0, 1)
    nb_ok = r.random(n) < _expit(1.0 + 1.2 * d + cat_ease[actual] - 3.5 * (oov_nb - 0.23) + r.normal(0, 0.8, n))
    nn_ok = r.random(n) < _expit(1.8 + 1.4 * d + 0.5 * cat_ease[actual] - 2.0 * (oov_nn - 0.23) + r.normal(0, 0.8, n))
    nb_conf = _expit(-1.1 + 0.7 * d + 1.0 * nb_ok + r.normal(0, 0.7, n))
    nn_conf = _expit(3.0 + 0.8 * d + 1.8 * nn_ok + r.normal(0, 1.1, n))

    def wrong_pick(a):
        sib = [c for c in range(3 * (a // 3), 3 * (a // 3) + 3) if c != a]
        return r.choice(sib) if r.random() < 0.6 else r.choice(cat[cat != a])

    pred = {"nb": np.where(nb_ok, actual, [wrong_pick(a) for a in actual]),
            "nn": np.where(nn_ok, actual, [wrong_pick(a) for a in actual])}
    same = ~nb_ok & ~nn_ok & (r.random(n) < 0.35)
    pred["nn"][same] = pred["nb"][same]
    ids = [f"I{i:07d}" for i in range(n)]
    tokens = r.integers(3, 16, n)
    fold = np.random.default_rng(seed + 1).integers(0, n_folds, n)
    files = {}
    for tag, conf, oov in (("nb", nb_conf, oov_nb), ("nn", nn_conf, oov_nn)):
        out = pd.DataFrame({"ID": ids, "Vallen ID": [f"{i:011d}" for i in range(n)]})
        if labelled:
            out["fold"] = fold
            for lv in (1, 2, 3, 4):
                out[f"Actual Level {lv} ID"] = [label(lv, path[lv][c]) for c in actual]
        for lv in (1, 2, 3, 4):
            out[f"Predicted Level {lv} ID"] = [label(lv, path[lv][c]) for c in pred[tag]]
        for lv in (1, 2, 3, 4):
            out[f"Predicted Level {lv} Name"] = [f"Name {label(lv, path[lv][c])}" for c in pred[tag]]
        up = np.log(conf) - np.log1p(-conf)
        confs = {4: conf}
        for lv in (3, 2, 1):
            up = up + np.abs(r.normal(0.8, 0.5, n))
            confs[lv] = _expit(up)
        for lv in (1, 2, 3, 4):
            out[f"L{lv} Confidence"] = confs[lv].round(6)
        for lv in (1, 2, 3, 4):
            out[f"L{lv} Margin"] = np.clip(confs[lv] - (1 - confs[lv]) * r.random(n) * 1.2, -1, 1).round(6)
        out["n_tokens"] = tokens
        out["n_known"] = np.round(tokens * (1 - oov)).astype(int)
        out["oov_rate"] = oov.round(4)
        out["FullDesc"] = [f"ITEM {i}" for i in range(n)]
        p = folder / f"{tag}.csv"
        out.to_csv(p, index=False)
        side = {"model": tag, "n_folds": n_folds, "fold_seed": 0, "fold_key_col": "ID", "fold_method": "id_hash",
                "sample_frac": None, "sample_seed": None}
        p.with_suffix(".json").write_text(json.dumps(side))
        files[tag] = p
    return files["nb"], files["nn"]

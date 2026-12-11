"""End-to-end and unit tests on synthetic NB/NN prediction files.  pytest -q tests"""

import json

import numpy as np
import pandas as pd
import pytest

import synthetic
from ensclassifier import artifacts, config, crossval, deploy, features, fitting, inputs, paths, predict

LEVELS = synthetic.LEVELS


def _hp(**kw):
    base = dict(min_gain=0.01, min_folds_better=0.8, max_added=2, exclude_features=(), features_agree=None,
                features_disagree=None, nest_feature_choice=True, selection_max_rows=200_000, smoothing=20.0,
                pin_eps=1e-4, clip_eps=1e-6)
    base.update(kw)
    return config.HyperParams(**base)


@pytest.fixture
def files(tmp_path):
    return synthetic.make_files(tmp_path / "in", n=2500)


def test_join_and_columns(files):
    prep = inputs.prepare_input(*files, LEVELS, labelled=True, carry_cols=["Vallen ID"])
    df = prep.df
    assert len(df) == 2500 and df["ID"].is_unique
    for c in ["fold", "Actual Level 4 ID", "NB Predicted Level 4 ID", "NN L4 Confidence", "NB L4 Margin",
              "NN oov_rate", "NB n_tokens", "Vallen ID"]:
        assert c in df.columns
    assert df["Vallen ID"].iloc[0] == "00000000000"          # identifiers stay text


def test_fold_mismatch_is_refused(files):
    nb, nn = files
    side = json.loads(nn.with_suffix(".json").read_text())
    side["fold_seed"] = 1
    nn.with_suffix(".json").write_text(json.dumps(side))
    with pytest.raises(ValueError):
        inputs.prepare_input(nb, nn, LEVELS, labelled=True, check_fold_match=True)
    prep = inputs.prepare_input(nb, nn, LEVELS, labelled=True)          # default: warn and continue
    assert any("different fold settings" in n for n in prep.metadata["notes"])


def test_row_fold_mismatch_is_optional(files, tmp_path):
    nb, nn = files
    df = pd.read_csv(nn, dtype=str, keep_default_na=False)
    df["fold"] = ((df["fold"].astype(int) + 1) % 5).astype(str)        # same folds, numbered differently
    df["ID"] = "  " + df["ID"]                                           # stray spaces must not break the join
    bad = tmp_path / "nn_bad.csv"
    df.to_csv(bad, index=False)
    with pytest.raises(ValueError, match="different fold"):
        inputs.prepare_input(nb, bad, LEVELS, labelled=True, check_fold_match=True)
    prep = inputs.prepare_input(nb, bad, LEVELS, labelled=True)
    assert len(prep.df) == 2500 and prep.metadata["report"]["fold_mismatch_rows"] == 2500
    nb_folds = pd.read_csv(nb, dtype=str).set_index("ID")["fold"].astype(int)
    assert (prep.df.set_index("ID")["fold"] == nb_folds.loc[prep.df["ID"]].values).all()   # NB's folds kept
    tab = inputs.fold_crosstab(prep.df["fold"], (prep.df["fold"] + 1) % 5)
    assert ((tab > 0).sum(axis=1) == 1).all()                            # a pure renumbering shows one cell per row


def test_negative_margins_are_kept(files):
    prep = inputs.prepare_input(*files, LEVELS, labelled=True)
    cols = features.make_columns(LEVELS)
    F = features.row_features(prep.df, cols, _hp().feature_settings())
    m = pd.to_numeric(prep.df["NB L4 Margin"])
    assert (m < 0).any()
    np.testing.assert_allclose(F["nb_margin"], m.clip(-1, 1))


def test_saved_coefficients_reproduce_fitted_models(files):
    """score_frame (what notebook 04 uses) must give the probabilities of the fitted regime models."""
    prep = inputs.prepare_input(*files, LEVELS, labelled=True)
    data, cols, has_A, has_D, _ = deploy.prepare_training_rows(prep.df, LEVELS)
    hp = _hp(features_agree=("lo_nb", "lo_nn", "nb_oov_rate"), features_disagree=("lo_nb", "lo_nn", "same_parent"))
    RF, impute = fitting.candidate_frame(data, cols, hp.feature_settings())
    F = RF.join(features.cross_fit_history(data, data["_fold"], cols, hp.feature_settings()))
    entry = fitting.choose_and_fit(data, F, hp, has_A, has_D)
    model = fitting.package_model(data, F, cols, hp, impute, list(hp.features_agree), list(hp.features_disagree),
                                  entry["model_A"].coefficient_dict(), entry["model_D"].coefficient_dict(), has_A, has_D)
    s = features.score_frame(data, model)
    d = fitting.decide(data, F, entry["model_A"], entry["model_D"], cols)
    np.testing.assert_allclose(s["p_correct"].astype(float), d["p_correct"].astype(float), atol=1e-8)
    assert (s["final_pred"].astype(str) == d["final_pred"].astype(str)).all()


def test_final_path_follows_the_chosen_model(files):
    prep = inputs.prepare_input(*files, LEVELS, labelled=True)
    cols = features.make_columns(LEVELS)
    df = prep.df.head(50)
    scored = pd.DataFrame({"status": "scored", "chosen_from": ["NN"] * 25 + ["NB"] * 25}, index=df.index)
    out = features.final_paths(df, scored, cols)
    assert (out["Predicted Level 2 ID"][:25].values == df["NN Predicted Level 2 ID"][:25].values).all()
    assert (out["Predicted Level 2 ID"][25:].values == df["NB Predicted Level 2 ID"][25:].values).all()


def test_evaluation_resume_and_training(files, tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr(paths, "MODELS_DIR", tmp_path / "models")
    (tmp_path / "outputs").mkdir()
    (tmp_path / "models").mkdir()
    prep = inputs.prepare_input(*files, LEVELS, labelled=True)
    ev = crossval.Evaluation.create(prep, [_hp()], config.EvalSettings(), LEVELS)
    first = ev.run(n_jobs=1)
    assert bool(first.loc[0, "complete"])
    ev._pred_path(0, 2).unlink()
    ev2 = crossval.Evaluation.open(ev.folder.name, [_hp()], config.EvalSettings())
    second = ev2.run(n_jobs=1)
    assert abs(second.loc[0, "log_loss"] - first.loc[0, "log_loss"]) < 1e-10   # same fold refit identically
    table = ev2.prediction_table(0)
    assert len(table) == len(prep.df) and table["p_correct"].between(0, 1).all()

    model, report = deploy.train_final(prep.df, LEVELS, _hp(), n_jobs=1, verbose=False)
    artifacts.save_model(paths.MODELS_DIR / "model_20260101_000000", model, _hp(), report, {})
    loaded = artifacts.load_model("latest")
    new_nb, new_nn = synthetic.make_files(tmp_path / "new", n=300, seed=3, labelled=False)
    new = inputs.prepare_input(new_nb, new_nn, LEVELS, labelled=False)
    sc = predict.score_items(new.df, loaded.model)
    assert (sc["status"] == "scored").all()
    out = predict.output_table(new.df, sc, loaded.model["columns"], LEVELS)
    assert [c for c in out.columns if c.startswith("Predicted Level")] == [f"Predicted {c}" for c in LEVELS]


def test_spline_basis_is_straight_beyond_the_outer_knots():
    knots = [-2.0, 0.0, 1.0, 3.0]
    x = np.array([3.0, 4.0, 5.0, 6.0])
    for term in features.rcs_basis(x, knots):
        assert np.allclose(np.diff(term, 2), 0, atol=1e-9)           # linear past the last knot
        assert np.allclose(features.rcs_basis(np.array([-5.0, -3.0]), knots)[0], 0)


def test_spline_model_saves_and_reproduces(files, tmp_path, monkeypatch):
    """With spline_knots the knots are saved per regime and scoring a saved model reproduces the fit."""
    monkeypatch.setattr(paths, "MODELS_DIR", tmp_path / "models")
    (tmp_path / "models").mkdir()
    prep = inputs.prepare_input(*files, LEVELS, labelled=True)
    hp = _hp(spline_knots=5, clip_eps=1e-12)
    model, report = deploy.train_final(prep.df, LEVELS, hp, n_jobs=1, verbose=False)
    for regime in ("agree", "disagree"):
        part = model[regime]
        assert set(part["knots"]) == {"lo_nb", "lo_nn"}
        assert {"lo_nb_rcs1", "lo_nn_rcs3"} <= set(part["features"])
        assert not any(features.is_spline(f) for f in part["feature_ranges"])
    assert report["info"]["agree_max_diff_vs_selection_fit"] < 1e-5
    artifacts.save_model(paths.MODELS_DIR / "model_20260101_000000", model, hp, report, {})
    loaded = artifacts.load_model("latest")
    a = predict.score_items(prep.df.head(500), model)
    b = predict.score_items(prep.df.head(500), loaded.model)
    np.testing.assert_allclose(a["p_correct"].astype(float), b["p_correct"].astype(float), atol=1e-12)


def test_spline_fit_matches_decide(files):
    prep = inputs.prepare_input(*files, LEVELS, labelled=True)
    data, cols, has_A, has_D, _ = deploy.prepare_training_rows(prep.df, LEVELS)
    hp = _hp(spline_knots=4, features_agree=("lo_nb", "lo_nn"), features_disagree=("lo_nb", "lo_nn"))
    RF, impute = fitting.candidate_frame(data, cols, hp.feature_settings())
    entry = fitting.choose_and_fit(data, RF, hp, has_A, has_D)
    mA, mD = entry["model_A"], entry["model_D"]
    assert mA.features == ["lo_nb", "lo_nn", "lo_nb_rcs1", "lo_nb_rcs2", "lo_nn_rcs1", "lo_nn_rcs2"]
    model = fitting.package_model(data, RF, cols, hp, impute, mA.features, mD.features, mA.coefficient_dict(),
                                  mD.coefficient_dict(), has_A, has_D, mA.knots, mD.knots)
    s = features.score_frame(data, model)
    d = fitting.decide(data, RF, mA, mD, cols)
    np.testing.assert_allclose(s["p_correct"].astype(float), d["p_correct"].astype(float), atol=1e-8)


def test_confidence_band_tables(files, tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "OUTPUTS_DIR", tmp_path / "outputs")
    (tmp_path / "outputs").mkdir()
    from ensclassifier import checks

    prep = inputs.prepare_input(*files, LEVELS, labelled=True)
    ev = crossval.Evaluation.create(prep, [_hp(spline_knots=5, max_added=0)], config.EvalSettings(), LEVELS)
    ev.run(n_jobs=1, verbose=False)
    H = ev.scored_rows(0)
    base = checks.baselines(H, ev.baseline_data(0))
    bands = checks.confidence_bands(H, base, ev.cols)
    t = bands["Agree: by NN confidence"]
    assert t["n"].sum() == int(H.agree.sum()) and "straight gap" in t.columns
    assert "ensemble z" in bands["Disagree: by NB confidence"].columns
    cover = checks.coverage_at(H, base)
    assert ("Agree, straight-line model", 0.95) in cover.index

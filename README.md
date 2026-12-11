# Ensemble (NB + NN Category Classifier)

Combines the predictions of the **NB Category Classifier** and the **NN Category Classifier** (the
`Autoclassifier Repos` folder) into one final category per item, with a calibrated probability that it
is correct. It replaces the `Ensemble` repo and follows the same conventions as the NB and NN repos:
four notebooks with settings cells at the top, timestamped output folders with JSON metadata,
checkpointed and resumable evaluation, optional grid search, a blacklist, and optional MLflow tracking.
It does not pull data: its inputs are the two repos' prediction files.

## Workflow

| notebook | purpose | writes |
|---|---|---|
| `notebooks/01_build_input.ipynb` | read the NB and NN prediction files, check their folds match, join them on `ID` | `data/<ts>/` |
| `notebooks/02_evaluation.ipynb` | evaluate (or grid-search) the ensemble on rows its models did not learn from, with the checks of the old calibration notebook | `outputs/evaluation_<ts>/` |
| `notebooks/03_train_to_deploy.ipynb` | choose features and fit on all labelled rows; save the model | `models/model_<ts>/` |
| `notebooks/04_batch_predict.ipynb` | combine the two repos' batch predictions for new items | `outputs/predictions_<ts>/` |

Inputs are given as explicit file paths (`NB_FILE`, `NN_FILE`):

- **Labelled** (notebooks 02, 03): each repo's out-of-fold file,
  `outputs/evaluation_<ts>/best/oof_predictions.csv`, with its `oof_predictions.json` sidecar next to it.
  The two should use the same folds (`N_FOLDS`, `FOLD_SEED`, `FOLD_KEY_COL`, and `SAMPLE_FRAC` if used).
  With `CHECK_FOLD_MATCH = False` (default), a difference in the sidecars' fold settings or in any item's
  fold is reported, with a table of rows per (NB fold, NN fold), and the NB file's folds are used.
  `True` stops with an error instead. Both inputs are out-of-fold predictions either way.
- **Unlabelled** (notebook 04): each repo's batch predictions for the same items,
  `outputs/predictions_<ts>/predictions_<ts>.csv`.

Notebooks 02-04 read and join the two files themselves in one quiet cell, or use a folder written by
notebook 01 (`PREPARED_INPUT = "<ts>"` or `"latest"`).

### Running on Databricks

Clone the repo as a Git folder; the notebooks find the package themselves. scikit-learn, statsmodels and
MLflow are preinstalled. Run the tests once per cluster: `%pip install pytest`, then
`!python -m pytest -q ../tests`. `tests/synthetic.py` can also write synthetic NB/NN prediction files for
trying the notebooks without real ones.

## Folder structure

```
data/
  blacklists/            one-column lists of items to exclude (first column = ID)
  <ts>/                  output of notebook 01
models/model_<ts>/       trained ensembles (see below)
ensclassifier/           the Python package used by the notebooks
notebooks/               01-04
outputs/
  evaluation_<ts>/       notebook 02 checkpoints, results, exported out-of-fold predictions, checks, plots
  predictions_<ts>/      notebook 04 predictions + metadata
tests/                   pytest + synthetic data
```

`paths`, `tracking` and `evaluation` are identical to the NB/NN repos' modules (apart from the package
name). The method itself is in `features` (the feature definitions and `score_frame`, shared by fitting
and scoring), `fitting` (regimes, feature selection, fits), `checks`, `crossval`, `deploy`, `predict`.

## The method (unchanged from the old repo)

- **Two regimes.**
  - *Agree*: NB and NN name the same category. A logistic regression gives P(correct).
  - *Disagree*: they differ. A multinomial logistic regression gives P(NB right), P(NN right) and
    P(neither right). The final category is NB's pick if P(NB right) ≥ P(NN right), otherwise NN's.
    `p_correct` is the chosen probability.
- **Features.** Both regimes always use the two confidences as log-odds. With `spline_knots` ≥ 3 they
  also always get restricted cubic spline terms of each log-odds, so P(correct) can bend where
  accuracy does not rise steadily with confidence. The knots sit at quantiles of each regime's fitting
  rows and are saved with the model. Other candidate features are added only if they help:
  - combinations of the two confidences
  - how far down the hierarchy the picks agree
  - parent-level confidences
  - readability (`oov_rate`, number of tokens)
  - margins
  - category history: how each model has done on the predicted category before, and on this pair of
    conflicting picks
- **Selection.** Forward selection by cross-validated log loss. A candidate is added only if it lowers
  log loss by at least `min_gain` and does so in at least `min_folds_better` of the folds, up to
  `max_added` features per regime.
- **Fitting.** All fits are unpenalised maximum likelihood. The category-history features are
  cross-fitted, so no row sees its own outcome. The final fit (statsmodels) reports standard errors.

**Adapted to the new NB/NN outputs.** Both models now report the same columns, so the old per-model
column names are gone; a single definition (`features.make_columns`) covers both. Margins are used as
they are, because they can now be negative. `nn_log_entropy` is dropped, since the new NN does not
report entropy. `nb_margin` is a normal candidate again, because every NB output now has a margin. The
final output gives the whole path (`Predicted Level 1-4 ID` and names) from the chosen model, not just
the level-4 category. The review queue was removed.

## Hyperparameters

`min_gain`, `min_folds_better`, `max_added`, `exclude_features`, `features_agree` / `features_disagree`
(fixed lists instead of searching), `nest_feature_choice`, `selection_max_rows`, `smoothing`, `pin_eps`,
`clip_eps` (use 1e-12), `spline_knots` (0 = straight lines; 6 recommended). All are listed in notebooks 02 and 03. With `GRID_SEARCH = True`, notebook 02 evaluates every
combination. Notebook 02 prints the best one in the format notebook 03 takes.

## Evaluation, checkpoints and resuming

- `EVALUATION = "folds"` (default): for each fold of the out-of-fold files, the other folds build the
  category-history tables, choose the features (`nest_feature_choice = True`) and fit both regimes, and
  the fold is scored.
- `EVALUATION = "holdout"`: a stratified random hold-out is scored once.

Every (candidate, fold) result is written as soon as it is done. If the session dies, set
`RESUME_FROM = "evaluation_<ts>"` and re-run: finished work is skipped, and new grid values are
appended.

Notebook 02 then runs the old notebook's checks on the best candidate:

- **6a** choice against simple rules, with a sign test
- **6b** calibration slope/intercept, ECE, log loss, Brier, AUC, and what the extra features bought
- **6b-2** calibration within bands of each model's own raw confidence (finer at the top), beside the
  straight-line model, plus the items reaching P(correct) ≥ 0.90 / 0.95 / 0.98 and their accuracy.
  Written to `best/confidence_bands/`. The 6b/6c plots group items by the ensemble's own output, where a
  logistic fit looks calibrated almost by construction. These tables are the stricter check.
- **6c** calibration of all three disagreement outcomes
- **6d** mismatched-confidence quartiles
- **6e** calibration per category
- **6f** P(neither) bands
- **6g** stability across folds

It also shows the NB/NN-style bucket table and plots on `p_correct`, with the green line at
`TARGET_ACCURACY`.

## Saved model folder

| File | Contents |
|---|---|
| `coefficients.json` | Same `with-features` format as the old `ensemble_coefficients_with_features.json`: columns, feature settings, imputation values, category-history tables, and per regime the features, coefficients and fitted feature ranges |
| `hyperparameters.json` | The hyperparameters used |
| `training_data.json` | The input files, both models' sidecars, row counts |
| `selection_<regime>.csv` | The selection steps |
| `coefficients_<regime>.csv` | Coefficients, with standard errors |
| `features.csv` | The chosen features |
| `manifest.json` | Fingerprint, versions |

Notebook 03 reloads the saved model and checks that it scores identically.

**Retrain the ensemble whenever NB or NN is retrained.** Its coefficients and category-history tables
describe the models whose out-of-fold predictions it was fitted on.

## Output format

Both the out-of-fold file and batch predictions are comma-separated, with these columns:

```
ID, [fold], [Actual Level 1-4 ID], Predicted Level 1-4 ID, [Predicted Level 1-4 Name],
p_correct, chosen_from, regime, status, p_nb_right, p_nn_right, p_neither,
NB Predicted Level 4 ID, NN Predicted Level 4 ID, NB L4 Confidence, NN L4 Confidence, [carried columns]
```

## MLflow

With `USE_MLFLOW = True` the notebooks log the following:

| Notebook | What is logged |
|---|---|
| 01 | Input files and row counts |
| 02 | Evaluation settings; one nested run per candidate (parameters, accuracy / log loss / Brier / ECE / choice accuracy, per-fold metrics as steps); results; plots |
| 03 | Hyperparameters, chosen features, and the model folder |
| 04 | Model used, row counts, expected accuracy, and accuracy when labels are present |

`MLFLOW_EXPERIMENT` takes a workspace path such as `"/Users/patrick.white@vallen.com/ensemble"`; it is
created if it doesn't exist.

## Removed from the old repo

The review queue (`needs_review`, `review_reason`, `REVIEW_THRESHOLD`, `NEITHER_THRESHOLD`), the
synthetic-data fallback inside the notebooks (now `tests/synthetic.py`), the reference-file formula check,
and support for the older coefficient formats (agreement-only, with-disagreement).
`ensemble_calibration_with_features.ipynb` at the top level is the old notebook, kept for reference only;
delete it when no longer needed.

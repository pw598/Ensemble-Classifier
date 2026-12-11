"""ensclassifier - combines the NB and NN category classifiers' predictions.

Modules (* = identical to the NB/NN repos' modules, apart from the package name)
    paths*       repo folders, timestamps, finding the latest model/evaluation
    tracking*    optional MLflow logging
    evaluation*  confidence-bucket tables and plots (used on P(correct))
    config       the method's hyperparameters, grid expansion, evaluation settings
    data         blacklist, JSON, saving/loading the joined input
    inputs       reading the NB / NN prediction files and joining them
    features     feature definitions and score_frame (shared by fitting and scoring)
    fitting      regimes, forward feature selection, fits, decisions, final refit
    checks       calibration and choice checks on out-of-sample rows
    crossval     checkpointed evaluation / grid search
    deploy       training the deployable model on all labelled rows
    artifacts    saving / loading model folders
    predict      scoring new items, output table, batch checks

Submodules are imported explicitly (e.g. `from ensclassifier import inputs`).
"""

__version__ = "1.0.0"

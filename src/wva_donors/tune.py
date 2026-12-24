"""Optional hyperparameter tuning for the XGBoost model with Optuna.

The main pipeline uses a fixed, deliberately conservative set of XGBoost
settings so that a run is fast and reproducible. This module is the honest
version of "we picked those numbers for a reason": it searches the parameter
space with Optuna and reports the best settings it finds, scored by cross
validated Cohen's Kappa.

It is kept out of the default pipeline on purpose, because a search takes far
longer than a single fit and a continuous integration run should stay quick.
Run it yourself when you want to re tune::

    python -m wva_donors.tune --trials 40

The settings it prints can then be copied into ``config.XGB_PARAMS``.
"""

from __future__ import annotations

import argparse
import logging
from typing import Any

import optuna
import pandas as pd
from sklearn.metrics import cohen_kappa_score, make_scorer
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from xgboost.sklearn import XGBClassifier

from wva_donors import clean
from wva_donors import config as cfg
from wva_donors.config import Paths
from wva_donors.features import build_modelling_frame
from wva_donors.model import make_preprocessor, split_data

log = logging.getLogger("wva_donors.tune")


def _objective(trial: optuna.Trial, X: pd.DataFrame, y: pd.Series) -> float:
    """One Optuna trial: fit XGBoost with sampled params, score by CV Kappa."""
    params: dict[str, Any] = {
        "n_estimators": trial.suggest_int("n_estimators", 150, 500, step=50),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "eval_metric": "logloss",
        "random_state": cfg.RANDOM_STATE,
    }
    pipe = Pipeline(
        [
            ("prep", make_preprocessor(scale_numeric=False)),
            ("clf", XGBClassifier(**params)),
        ]
    )
    kappa_scorer = make_scorer(cohen_kappa_score)
    scores = cross_val_score(pipe, X, y, cv=3, scoring=kappa_scorer)
    return float(scores.mean())


def tune(feat: pd.DataFrame, n_trials: int = 40) -> dict[str, Any]:
    """Search XGBoost parameters and return the best set and its score.

    Args:
        feat: The modelling frame.
        n_trials: How many parameter combinations to try.

    Returns:
        A dict with the best parameters and the best cross validated Kappa.
    """
    X_tr, _, y_tr, _ = split_data(feat)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=cfg.RANDOM_STATE),
    )
    study.optimize(lambda t: _objective(t, X_tr, y_tr), n_trials=n_trials)
    return {"best_params": study.best_params, "best_cv_kappa": round(study.best_value, 4)}


def main(argv: list[str] | None = None) -> int:
    """Entry point: run a search and print the best settings."""
    ap = argparse.ArgumentParser(prog="wva-tune", description="Tune XGBoost with Optuna.")
    ap.add_argument("--trials", type=int, default=40, help="number of trials (default 40)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    paths = Paths.from_root()
    frames = clean.load_cleaned(paths) if clean.has_cleaned(paths) else clean.clean_all(paths)
    feat, _ = build_modelling_frame(frames)
    result = tune(feat, n_trials=args.trials)
    log.info("Best CV Kappa: %s", result["best_cv_kappa"])
    log.info("Best params:")
    for key, value in result["best_params"].items():
        log.info("    %s: %s", key, value)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

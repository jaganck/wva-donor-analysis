"""Tests for the optional Optuna tuning stage.

Only a tiny search is run here (two trials), enough to prove the wiring works
without slowing the suite down. The real tuning is user invoked.
"""

from __future__ import annotations

import pandas as pd

from wva_donors import tune


def test_tune_returns_valid_params(modelling: tuple[pd.DataFrame, dict]):
    feat, _ = modelling
    result = tune.tune(feat, n_trials=2)
    assert set(result) == {"best_params", "best_cv_kappa"}
    params = result["best_params"]
    # The search space bounds should hold for whatever it picked.
    assert 150 <= params["n_estimators"] <= 500
    assert 3 <= params["max_depth"] <= 8
    assert 0.01 <= params["learning_rate"] <= 0.2
    assert -1.0 <= result["best_cv_kappa"] <= 1.0

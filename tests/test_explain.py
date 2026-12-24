"""Tests for the SHAP explanation stage."""

from __future__ import annotations

import pandas as pd

from wva_donors import explain, model


def test_shap_top_features_cover_the_model(modelling: tuple[pd.DataFrame, dict]):
    feat, _ = modelling
    trained = model.train(feat)
    out = explain.run(trained.model, trained.X_test)
    top = out["top_features"]
    # There is at least one feature, each has the three expected fields, and the
    # importance scores come back sorted from most to least important.
    assert len(top) >= 1
    for row in top:
        assert set(row) == {"feature", "mean_abs_shap", "direction"}
        assert row["direction"] in {"up", "down", "flat"}
    scores = [r["mean_abs_shap"] for r in top]
    assert scores == sorted(scores, reverse=True)


def test_feature_names_are_xgboost_safe(modelling: tuple[pd.DataFrame, dict]):
    feat, _ = modelling
    trained = model.train(feat)
    names = explain._feature_names(trained.model)
    # XGBoost rejects these characters in feature names.
    for name in names:
        for bad in ("[", "]", "<"):
            assert bad not in name


def test_summary_figure_is_written(modelling: tuple[pd.DataFrame, dict], tmp_path):
    feat, _ = modelling
    trained = model.train(feat)
    explain.run(trained.model, trained.X_test, fig_dir=tmp_path)
    assert (tmp_path / "shap_summary.png").exists()

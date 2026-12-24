"""Tests for stage 4, the models and the lift table."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from wva_donors import config as cfg
from wva_donors import model
from wva_donors.report import lift_chart_from_metrics
from wva_donors.report import main as report_main


def test_classification_metrics_on_known_values():
    y = [0, 0, 1, 1]
    pred = [0, 1, 1, 1]
    prob = [0.1, 0.6, 0.7, 0.9]
    m = model.classification_metrics(y, pred, prob)
    assert m["accuracy"] == 0.75
    assert m["precision"] == pytest.approx(0.667, abs=1e-3)
    assert m["recall"] == 1.0
    assert m["auc"] == 1.0
    assert m["kappa"] == 0.5


def test_metrics_do_not_crash_when_nothing_is_flagged():
    m = model.classification_metrics([0, 1], [0, 0], [0.2, 0.3])
    assert m["precision"] == 0.0
    assert m["recall"] == 0.0


class TestLiftTable:
    def test_shape_and_baseline(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, size=1000)
        tbl, baseline = model.lift_table(y, rng.random(1000))
        assert tbl["decile"].tolist() == list(range(1, 11))
        assert tbl["donors"].sum() == 1000
        assert baseline == pytest.approx(y.mean(), abs=1e-3)

    def test_perfect_ranker_puts_all_positives_on_top(self):
        y = np.array([1] * 30 + [0] * 70)
        tbl, baseline = model.lift_table(y, np.linspace(1, 0, 100))
        assert tbl["actual_repeat_rate"].tolist()[:3] == [1.0, 1.0, 1.0]
        assert tbl["actual_repeat_rate"].tolist()[3:] == [0.0] * 7
        assert baseline == 0.3
        assert tbl.loc[0, "lift_vs_baseline"] == pytest.approx(3.33, abs=0.01)

    def test_uneven_sizes_still_give_ten_groups(self):
        tbl, _ = model.lift_table(np.ones(1047), np.random.default_rng(1).random(1047))
        assert len(tbl) == 10
        assert tbl["donors"].max() - tbl["donors"].min() <= 1


@pytest.fixture(scope="module")
def trained(modelling, tmp_path_factory):
    feat, _ = modelling
    fig_dir = tmp_path_factory.mktemp("figs")
    return model.train(feat, fig_dir=fig_dir), fig_dir


@pytest.mark.slow
class TestTrain:
    def test_result_has_every_headline_field(self, trained):
        res, _ = trained
        m = res.metrics
        for key in [
            "logistic",
            "xgboost",
            "lightgbm",
            "calibration",
            "xgboost_confusion",
            "lift_table",
            "lift_top_decile",
        ]:
            assert key in m
        for name in ("logistic", "xgboost", "lightgbm"):
            assert set(m[name]) == {"kappa", "accuracy", "precision", "recall", "f1", "auc"}
        json.dumps(m)  # must be json friendly

    def test_calibration_reports_both_brier_scores(self, trained):
        res, _ = trained
        cal = res.metrics["calibration"]
        assert set(cal) == {"brier_raw", "brier_calibrated"}
        # A Brier score is a mean squared error on probabilities, so it sits in
        # [0, 1] and smaller is better.
        for value in cal.values():
            assert 0.0 <= value <= 1.0

    def test_split_sizes_follow_config(self, trained, modelling):
        res, _ = trained
        feat, _ = modelling
        assert res.metrics["n_train"] + res.metrics["n_test"] == len(feat)
        assert res.metrics["n_test"] == pytest.approx(len(feat) * cfg.TEST_SIZE, abs=1)
        assert np.asarray(res.metrics["xgboost_confusion"]).sum() == res.metrics["n_test"]

    def test_model_learns_something_on_the_sample(self, trained):
        res, _ = trained
        # The sample has a real channel signal, so the ranking beats a coin flip.
        assert res.metrics["xgboost"]["auc"] > 0.55
        assert res.metrics["lift_top_decile"] > res.metrics["baseline_repeat_rate"]

    def test_fitted_model_scores_new_rows(self, trained):
        res, _ = trained
        p = res.model.predict_proba(res.X_test.head(5))[:, 1]
        assert p.shape == (5,)
        assert ((p >= 0) & (p <= 1)).all()

    def test_training_is_reproducible(self, trained, modelling):
        res, _ = trained
        again = model.train(modelling[0])
        assert again.metrics == res.metrics

    def test_lift_chart_is_saved(self, trained):
        _, fig_dir = trained
        assert (fig_dir / "lift_by_decile.png").stat().st_size > 0


def test_lift_chart_from_committed_metrics(tmp_path):
    metrics = {
        "models": {
            "baseline_repeat_rate": 0.4,
            "lift_table": [
                {"decile": d, "donors": 10, "actual_repeat_rate": r, "lift_vs_baseline": r / 0.4}
                for d, r in enumerate([0.8, 0.6, 0.5, 0.4, 0.4, 0.3, 0.3, 0.2, 0.2, 0.1], start=1)
            ],
        }
    }
    src = tmp_path / "metrics.json"
    src.write_text(json.dumps(metrics))
    out = lift_chart_from_metrics(src, tmp_path / "figs" / "lift.png")
    assert out.exists()


def test_plot_lift_accepts_a_dataframe(tmp_path):
    tbl = pd.DataFrame({"decile": [1, 2], "actual_repeat_rate": [0.7, 0.2]})
    assert model.plot_lift(tbl, 0.45, tmp_path / "l.png").exists()


def test_report_cli_redraws_from_the_committed_metrics(tmp_path):
    from pathlib import Path

    metrics = Path(__file__).resolve().parents[1] / "outputs" / "metrics.json"
    out = tmp_path / "lift.png"
    assert report_main(["--metrics", str(metrics), "--out", str(out)]) == 0
    assert out.read_bytes()[:4] == b"\x89PNG"

"""Tests for stage 5, the Kaplan-Meier analysis."""

from __future__ import annotations

import json
import math

import pandas as pd
import pytest

from wva_donors import survival


def _feat(rows):
    return pd.DataFrame(
        rows, columns=["first_gift_date", "second_gift_date", "Attribution_Channel"]
    )


def test_survival_frame_durations_and_censoring():
    feat = _feat(
        [
            ("2020-01-01", "2020-01-31", "Website"),  # gave again after 30 days
            ("2026-03-08", None, "Website"),  # censored at the extract date
            ("2020-01-01", "2019-12-01", "Website"),  # data error, dropped
            ("2026-04-01", None, "Website"),  # first gift after extract, dropped
        ]
    )
    out = survival.build_survival_frame(feat, extract_date=pd.Timestamp("2026-03-18"))
    assert out["duration"].tolist() == [30.0, 10.0]
    assert out["event"].tolist() == [1, 0]


def test_run_on_sample_returns_medians_and_saves_chart(modelling, tmp_path):
    feat, _ = modelling
    res = survival.run(feat, fig_dir=tmp_path)
    assert (tmp_path / "survival_by_channel.png").exists()
    assert res["n_donors"] > 0
    assert 0 < res["event_rate"] < 1
    assert res["median_days_by_channel"]
    # Direct Mail donors come back fastest in the sample, as in the real data.
    medians = {k: v for k, v in res["median_days_by_channel"].items() if v is not None}
    assert min(medians, key=medians.get) == "Direct Mail"
    json.loads(json.dumps(res, allow_nan=False))  # strict json, no Infinity


def test_curve_that_never_halves_reports_none():
    rows = [("2020-01-01", None, "Website")] * 60 + [("2020-01-01", "2020-03-01", "Website")] * 5
    res = survival.run(_feat(rows), extract_date=pd.Timestamp("2024-01-01"))
    assert res["median_days_by_channel"]["Website"] is None
    assert res["overall_median_days_to_second_gift"] is None


def test_small_channels_get_no_curve():
    rows = [("2020-01-01", "2020-02-01", "Website")] * 60 + [("2020-01-01", None, "Legacy")] * 10
    res = survival.run(_feat(rows), extract_date=pd.Timestamp("2024-01-01"))
    assert set(res["median_days_by_channel"]) == {"Website"}
    assert res["median_days_by_channel"]["Website"] == pytest.approx(31.0)


def test_finite_or_none():
    assert survival._finite_or_none(math.inf) is None
    assert survival._finite_or_none(12.0) == 12.0

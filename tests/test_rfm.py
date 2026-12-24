"""Tests for the RFM segmentation stage."""

from __future__ import annotations

import pandas as pd

from wva_donors import rfm
from wva_donors.rfm import SEGMENT_ORDER


def test_rfm_scores_are_in_range(frames: dict[str, pd.DataFrame]):
    out = rfm.compute_rfm(frames["donations"])
    for col in ("r_score", "f_score", "m_score"):
        assert out[col].min() >= 1
        assert out[col].max() <= 5
    # One row per donor.
    assert out.index.is_unique


def test_every_segment_is_a_known_label(frames: dict[str, pd.DataFrame]):
    out = rfm.compute_rfm(frames["donations"])
    assert set(out["segment"]).issubset(set(SEGMENT_ORDER))


def test_recency_scoring_is_reversed(frames: dict[str, pd.DataFrame]):
    out = rfm.compute_rfm(frames["donations"])
    # A more recent donor (fewer days) should not score lower on recency than a
    # less recent one, so recency score and recency days move in opposite ways.
    corr = out["recency_days"].corr(out["r_score"])
    assert corr < 0


def test_run_writes_figure_and_summary(frames: dict[str, pd.DataFrame], tmp_path):
    out = rfm.run(frames["donations"], fig_dir=tmp_path)
    assert (tmp_path / "rfm_segments.png").exists()
    assert len(out["segments"]) >= 1
    for row in out["segments"]:
        assert set(row) == {"segment", "donors", "mean_total_gift"}

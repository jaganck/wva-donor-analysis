"""Tests for stage 3, the descriptive charts."""

from __future__ import annotations

from wva_donors import eda


def test_run_saves_three_charts(modelling, tmp_path):
    feat, _ = modelling
    saved = eda.run(feat, tmp_path / "figures")
    assert [p.name for p in saved] == [
        "repeat_split.png",
        "repeat_by_channel.png",
        "repeat_by_gift_size.png",
    ]
    for path in saved:
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_charts_cope_with_a_single_class(modelling, tmp_path):
    feat, _ = modelling
    one_class = feat.assign(y=0)
    assert eda.chart_repeat_split(one_class, tmp_path).exists()

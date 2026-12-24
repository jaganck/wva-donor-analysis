"""Check that the headline numbers in the README match the committed results.

``outputs/metrics.json`` holds the aggregate results of the real run on the
private World Vision data. These tests stop the README and the committed
results from drifting apart.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
METRICS = json.loads((ROOT / "outputs" / "metrics.json").read_text())
README = (ROOT / "README.md").read_text(encoding="utf-8")


def _pct(x: float) -> str:
    return f"{round(x * 100)}%"


@pytest.mark.parametrize(
    "expected",
    [
        f"{METRICS['donor_base']['donors_modelled']:,}",
        f"{METRICS['donor_base']['donors_dropped_already_regular']:,}",
        f"{METRICS['models']['n_test']:,}",
        f"{METRICS['donor_base']['repeat_rate'] * 100:.1f}%",
        f"{METRICS['models']['xgboost']['kappa']:.2f}",
        f"{METRICS['models']['xgboost']['auc']:.2f}",
        _pct(METRICS["models"]["xgboost"]["precision"]),
        _pct(METRICS["models"]["lift_top_decile"]),
        _pct(METRICS["models"]["lift_table"][-1]["actual_repeat_rate"]),
        f"{METRICS['survival']['median_days_by_channel']['Direct Mail']:.0f} days",
    ],
)
def test_readme_quotes_the_committed_results(expected):
    assert expected in README


def test_readme_figures_exist():
    import re

    for path in re.findall(r"\]\((outputs/figures/[^)]+\.png)\)", README):
        assert (ROOT / path).exists(), path

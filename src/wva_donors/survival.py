"""Stage 5: Kaplan-Meier analysis of time to the second gift.

The classification model answers "will this donor give again". This stage
answers a different and complementary question: "how long until they give
again, and how does that differ by channel".

Kaplan-Meier is built to handle censoring. Donors who joined recently and
simply have not had enough time to give a second gift yet are not counted as
failures, they are marked as still at risk. Ignoring that would make recent
joiners look like non repeaters and bias the result.

A Cox model is deliberately not fitted here. Kaplan-Meier alone gives a
clear, readable picture of time to second gift and the channel differences,
which is what the client needs.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd
from lifelines import KaplanMeierFitter
from matplotlib.figure import Figure

from wva_donors import config as cfg

MIN_DONORS_PER_CURVE = 50
TOP_N_CHANNELS = 4


def build_survival_frame(
    feat: pd.DataFrame, extract_date: pd.Timestamp = cfg.EXTRACT_DATE
) -> pd.DataFrame:
    """Build one row per donor with the two things Kaplan-Meier needs.

    * ``duration``: days from first gift to second gift, or to the extract
      date if there is no second gift yet
    * ``event``: 1 if a second gift was observed, 0 if the donor is censored

    Rows with a non positive duration (a second gift dated before the first,
    or a first gift after the extract) are data errors and are dropped.
    """
    first = pd.to_datetime(feat["first_gift_date"])
    second = pd.to_datetime(feat["second_gift_date"])
    gave_again = second.notna()
    end = second.where(gave_again, extract_date)

    out = pd.DataFrame(
        {
            "duration": (end - first).dt.days.astype("float64"),
            "event": gave_again.astype(int),
            "channel": feat["Attribution_Channel"],
        }
    )
    return out[out["duration"] > 0]


def _finite_or_none(value: float) -> float | None:
    """Kaplan-Meier returns infinity when a curve never drops below half."""
    return float(value) if value is not None and math.isfinite(value) else None


def run(
    feat: pd.DataFrame,
    fig_dir: Path | None = None,
    extract_date: pd.Timestamp = cfg.EXTRACT_DATE,
) -> dict[str, Any]:
    """Fit Kaplan-Meier overall and per channel, and save the curves.

    Args:
        feat: The modelling frame.
        fig_dir: When given, the chart is saved there as ``survival_by_channel.png``.
        extract_date: Date the data was extracted, used to censor open donors.

    Returns:
        Overall and per channel median days to the second gift (``None``
        when a curve never reaches the median), the donor count and the
        share who gave again.
    """
    surv = build_survival_frame(feat, extract_date)

    overall = KaplanMeierFitter().fit(surv["duration"], surv["event"], label="All donors")
    top_channels = surv["channel"].value_counts().nlargest(TOP_N_CHANNELS).index.tolist()

    fig = Figure(figsize=(8, 5))
    ax = fig.subplots()
    medians: dict[str, float | None] = {}
    for channel in top_channels:
        mask = surv["channel"] == channel
        if mask.sum() < MIN_DONORS_PER_CURVE:
            continue
        kmf = KaplanMeierFitter().fit(
            surv.loc[mask, "duration"], surv.loc[mask, "event"], label=channel
        )
        kmf.plot_survival_function(ax=ax, ci_show=False)
        medians[channel] = _finite_or_none(kmf.median_survival_time_)

    if fig_dir is not None:
        ax.set_title("Time to second one off gift, by first gift channel", color=cfg.WV_GREY)
        ax.set_xlabel("Days since first gift")
        ax.set_ylabel("Share with no second gift yet")
        ax.set_xlim(0, 365 * 3)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_dir / "survival_by_channel.png", dpi=cfg.FIG_DPI)

    return {
        "overall_median_days_to_second_gift": _finite_or_none(overall.median_survival_time_),
        "median_days_by_channel": medians,
        "n_donors": len(surv),
        "event_rate": round(float(surv["event"].mean()), 3),
    }

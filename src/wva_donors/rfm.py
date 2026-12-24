"""RFM segmentation of the donor base.

RFM (Recency, Frequency, Monetary) is the oldest and most widely used way to
segment donors, and it is usually the first step a fundraising team takes when
deciding who to contact with which ask. It scores every donor on three things:

* Recency: how long since their last gift (recent is better)
* Frequency: how many gifts they have given (more is better)
* Monetary: how much they have given in total (more is better)

Each donor gets a 1 to 5 score on each axis, and the combined score sorts them
into plain language segments like "Champions" and "At risk". This sits
alongside the predictive model: the model says who will come back, RFM says who
is already most valuable, and together they tell the team where to spend
attention.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from matplotlib.figure import Figure

from wva_donors import config as cfg


def compute_rfm(donations: pd.DataFrame, as_of: pd.Timestamp = cfg.EXTRACT_DATE) -> pd.DataFrame:
    """Build the recency, frequency and monetary values for every donor.

    Args:
        donations: Cleaned one off donations (one row per gift).
        as_of: The date recency is measured back from (the data extract date).

    Returns:
        One row per donor with recency (days), frequency (gift count), monetary
        (total paid) and a 1 to 5 score on each.
    """
    g = donations.groupby(cfg.ID_COL)
    rfm = pd.DataFrame(
        {
            "recency_days": (as_of - g["Fulfilment_Date"].max()).dt.days,
            "frequency": g["Fulfilment_Date"].size(),
            "monetary": g["Total_Paid"].sum(),
        }
    )

    # Score 1 to 5 on each axis. Recency is reversed: fewer days since the last
    # gift is a better (higher) score.
    rfm["r_score"] = _quintile(rfm["recency_days"], reverse=True)
    rfm["f_score"] = _quintile(rfm["frequency"], reverse=False)
    rfm["m_score"] = _quintile(rfm["monetary"], reverse=False)
    rfm["rfm_sum"] = rfm[["r_score", "f_score", "m_score"]].sum(axis=1)
    rfm["segment"] = rfm.apply(_segment, axis=1)
    return rfm


def _quintile(series: pd.Series, reverse: bool) -> pd.Series:
    """Cut a column into 1 to 5 scores, handling ties and sparse values.

    ``qcut`` fails when many values are identical (common for frequency, where
    most donors gave once), so we rank first and then bucket the ranks, which
    always produces five groups.
    """
    ranks = series.rank(method="first")
    labels = [5, 4, 3, 2, 1] if reverse else [1, 2, 3, 4, 5]
    scored = pd.qcut(ranks, 5, labels=labels)
    return scored.astype(int)


def _segment(row: pd.Series) -> str:
    """Turn the R, F and M scores into a plain language segment name."""
    r, f, m = row["r_score"], row["f_score"], row["m_score"]
    fm = (f + m) / 2
    if r >= 4 and fm >= 4:
        return "Champions"
    if r >= 3 and fm >= 3:
        return "Loyal"
    if r >= 4 and fm < 3:
        return "New or promising"
    if r <= 2 and fm >= 3:
        return "At risk"
    if r <= 2 and fm <= 2:
        return "Lapsed"
    return "Needs attention"


SEGMENT_ORDER = [
    "Champions",
    "Loyal",
    "New or promising",
    "Needs attention",
    "At risk",
    "Lapsed",
]


def plot_segments(rfm: pd.DataFrame, path: Path) -> Path:
    """Save a bar chart of how many donors fall in each segment."""
    counts = rfm["segment"].value_counts().reindex(SEGMENT_ORDER).fillna(0)
    fig = Figure(figsize=(9, 5))
    ax = fig.subplots()
    ax.bar(counts.index, counts.to_numpy(), color=cfg.WV_ORANGE)
    ax.set_ylabel("Donors")
    ax.set_title("Donor base by RFM segment", color=cfg.WV_GREY)
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=cfg.FIG_DPI)
    return path


def run(donations: pd.DataFrame, fig_dir: Path | None = None) -> dict[str, Any]:
    """Compute RFM, save the segment chart, and return a segment summary.

    Returns:
        A dict with the donor count and mean monetary value per segment.
    """
    rfm = compute_rfm(donations)
    summary = (
        rfm.groupby("segment")
        .agg(donors=("monetary", "size"), mean_total_gift=("monetary", "mean"))
        .round(2)
        .reindex(SEGMENT_ORDER)
        .dropna()
        .reset_index()
    )
    if fig_dir is not None:
        plot_segments(rfm, fig_dir / "rfm_segments.png")
    return {"segments": summary.to_dict(orient="records")}

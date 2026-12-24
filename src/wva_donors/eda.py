"""Stage 3: exploratory charts.

A small set of charts that describe the one off donor base and the repeat
behaviour the model is built on. Each is saved as a png. The charts use the
World Vision colours so they sit together as one set.

Figures are drawn with matplotlib's object API (``Figure``) rather than
``pyplot``, so no global plotting state or display backend is involved.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

from wva_donors import config as cfg

log = logging.getLogger(__name__)

REPEAT_LABEL = "Share who gave again within 24 months"


def _save(fig: Figure, path: Path) -> Path:
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=cfg.FIG_DPI)
    return path


def chart_repeat_split(feat: pd.DataFrame, fig_dir: Path) -> Path:
    """Donut of one time versus repeat donors on the clean base."""
    counts = feat[cfg.TARGET].value_counts().reindex([0, 1], fill_value=0)
    fig = Figure(figsize=(6, 5))
    ax = fig.subplots()
    ax.pie(
        counts,
        labels=["Gave once", "Gave again within 24 months"],
        autopct="%1.1f%%",
        colors=[cfg.WV_GREY, cfg.WV_ORANGE],
        startangle=90,
        wedgeprops={"width": 0.45},
    )
    ax.set_title("One off donors: who comes back", color=cfg.WV_GREY)
    return _save(fig, fig_dir / "repeat_split.png")


def chart_repeat_by_channel(feat: pd.DataFrame, fig_dir: Path, top_n: int = 6) -> Path:
    """Horizontal bars of repeat rate for the busiest first gift channels."""
    top = feat["Attribution_Channel"].value_counts().nlargest(top_n).index
    sub = feat[feat["Attribution_Channel"].isin(top)]
    rate = sub.groupby("Attribution_Channel")[cfg.TARGET].mean().sort_values()
    overall = float(feat[cfg.TARGET].mean())

    fig = Figure(figsize=(8, 5))
    ax = fig.subplots()
    ax.barh(rate.index, rate.to_numpy(), color=cfg.WV_ORANGE)
    ax.axvline(overall, color=cfg.WV_GREY, linestyle="--", label=f"overall {overall:.0%}")
    ax.set_xlabel(REPEAT_LABEL)
    ax.set_title("Repeat rate by first gift channel", color=cfg.WV_GREY)
    ax.legend()
    return _save(fig, fig_dir / "repeat_by_channel.png")


def chart_first_gift_band(feat: pd.DataFrame, fig_dir: Path) -> Path:
    """Bars of repeat rate by the size band of the first gift."""
    rate = feat.groupby("first_gift_band")[cfg.TARGET].mean().reindex(list(cfg.GIFT_BAND_LABELS))
    fig = Figure(figsize=(7, 5))
    ax = fig.subplots()
    ax.bar(rate.index, rate.to_numpy(), color=cfg.WV_GOLD)
    ax.set_ylabel(REPEAT_LABEL)
    ax.set_xlabel("First gift amount")
    ax.set_title("Repeat rate by first gift size", color=cfg.WV_GREY)
    return _save(fig, fig_dir / "repeat_by_gift_size.png")


def run(feat: pd.DataFrame, fig_dir: Path) -> list[Path]:
    """Draw every EDA chart into ``fig_dir`` and return the saved paths."""
    saved = [
        chart_repeat_split(feat, fig_dir),
        chart_repeat_by_channel(feat, fig_dir),
        chart_first_gift_band(feat, fig_dir),
    ]
    log.info("  saved %d EDA charts to %s", len(saved), fig_dir)
    return saved

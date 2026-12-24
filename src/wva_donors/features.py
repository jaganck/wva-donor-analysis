"""Stage 2: join the cleaned tables into one donor level modelling frame.

The frame has:

* one row per donor
* a clearly defined target (did they give a second one off gift within 24
  months of their first)
* features that are all knowable at or before the first gift, so the model
  never sees the future

The leakage guards are the important part and are commented where they happen.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TypedDict

import numpy as np
import pandas as pd

from wva_donors import config as cfg


class DonorBaseReport(TypedDict):
    """Counts that describe how the modelled donor base was built."""

    donors_total: int
    donors_dropped_already_regular: int
    donors_modelled: int
    repeat_rate: float


def first_and_second_gift(donations: pd.DataFrame) -> pd.DataFrame:
    """Find each donor's first gift (date and amount) and second gift date.

    Everything about the target and the timing is derived from these two
    dates. Gifts are ordered by date. The second gift is the donor's second
    gift row in that order, so two gifts on the same day count as a first
    and a second gift.

    Args:
        donations: Cleaned donations, one row per gift.

    Returns:
        A frame indexed by supporter ID with ``first_gift_date``,
        ``first_gift_amount`` and ``second_gift_date`` (``NaT`` when the donor
        only gave once).
    """
    ordered = donations.sort_values([cfg.ID_COL, "Fulfilment_Date"])
    by_donor = ordered.groupby(cfg.ID_COL, sort=True)

    first = ordered.drop_duplicates(subset=[cfg.ID_COL], keep="first").set_index(cfg.ID_COL)
    second = by_donor.nth(1).set_index(cfg.ID_COL)

    out = pd.DataFrame(
        {
            "first_gift_date": by_donor["Fulfilment_Date"].min(),
            "first_gift_amount": first["Total_Paid"],
        }
    )
    out["second_gift_date"] = second["Fulfilment_Date"].reindex(out.index)
    out.index.name = cfg.ID_COL
    return out


def add_target(gifts: pd.DataFrame, window_days: int = cfg.REPEAT_WINDOW_DAYS) -> pd.DataFrame:
    """Add ``gap_days`` and the target ``y`` (second gift within the window)."""
    gifts = gifts.copy()
    gap_days = (gifts["second_gift_date"] - gifts["first_gift_date"]).dt.days
    gifts["gap_days"] = gap_days
    gifts[cfg.TARGET] = ((gap_days >= 0) & (gap_days <= window_days)).astype(int)
    return gifts


def already_regular_mask(gifts: pd.DataFrame, ongoing: pd.DataFrame) -> pd.Series:
    """Flag donors who held a regular giving commitment before their first gift.

    If a donor had an ongoing (regular) commitment that started on or before
    their first one off gift, they were not a fresh one off donor, so they do
    not belong in this analysis. Keeping them would be leakage.
    """
    ongoing_start = ongoing.groupby(cfg.ID_COL)["Fulfilment_Date"].min()
    start = ongoing_start.reindex(gifts.index)
    return start.notna() & (start <= gifts["first_gift_date"])


def gift_band(amount: pd.Series) -> pd.Series:
    """Bucket the first gift amount into the size bands from the config."""
    bins = [-np.inf, *cfg.GIFT_BAND_EDGES, np.inf]
    return pd.cut(amount, bins=bins, labels=list(cfg.GIFT_BAND_LABELS)).astype(str)


def build_modelling_frame(
    frames: Mapping[str, pd.DataFrame],
) -> tuple[pd.DataFrame, DonorBaseReport]:
    """Join everything into one donor level frame with target and features.

    Args:
        frames: Cleaned tables. Needs ``donations``, ``ongoing`` and
            ``demographics``.

    Returns:
        The modelling frame (one row per fresh one off donor) and a small
        report of how many donors were kept and dropped.
    """
    donations = frames["donations"]
    demographics = frames["demographics"].set_index(cfg.ID_COL)
    ongoing = frames["ongoing"]

    gifts = add_target(first_and_second_gift(donations))

    # ----- Leakage guard: drop donors who were already regular givers -------
    regular = already_regular_mask(gifts, ongoing)
    n_dropped = int(regular.sum())
    gifts = gifts[~regular].copy()

    # ----- Donor features (all known at the first gift) ---------------------
    feat = gifts.join(demographics[["Age_At_Joining_WVA", "Address_State", "Helix_Community"]])

    # First gift channel and product category, taken from the first gift row.
    first_rows = (
        donations.sort_values([cfg.ID_COL, "Fulfilment_Date"])
        .drop_duplicates(subset=[cfg.ID_COL], keep="first")
        .set_index(cfg.ID_COL)
    )
    feat = feat.join(first_rows[["Attribution_Channel", "Product_Category"]])
    feat = feat.rename(columns={"Age_At_Joining_WVA": "age"})

    # Age at first gift from the donations table fills gaps in the demographics
    # age. Impossible values are treated as missing.
    age_at_gift = pd.to_numeric(first_rows["Age_At_Acquisition"], errors="coerce")
    age = feat["age"].fillna(age_at_gift.reindex(feat.index))
    feat["age"] = age.mask((age < cfg.MIN_VALID_AGE) | (age > cfg.MAX_VALID_AGE))

    # Whether WVA holds an age at all is itself a weak signal. This flag lets
    # the model use it without guessing a number.
    feat["age_recorded"] = feat["age"].notna().astype(int)

    # Month of the first gift. Giving around the Christmas appeal behaves
    # differently from giving mid year, and the month is known at the gift.
    feat["first_gift_month"] = feat["first_gift_date"].dt.month

    # Size band of the first gift, known at the gift.
    feat["first_gift_band"] = gift_band(feat["first_gift_amount"])

    report: DonorBaseReport = {
        "donors_total": int(len(gifts) + n_dropped),
        "donors_dropped_already_regular": n_dropped,
        "donors_modelled": len(feat),
        "repeat_rate": round(float(feat[cfg.TARGET].mean()), 4),
    }
    return feat.reset_index(), report


def reduce_categories(df: pd.DataFrame, cols: Sequence[str], top_n: int) -> pd.DataFrame:
    """Keep the ``top_n`` most common levels of each column, fold the rest into "Other".

    This stops rare levels from exploding the feature space. Missing values
    also become "Other".
    """
    df = df.copy()
    for col in cols:
        top = df[col].value_counts().nlargest(top_n).index
        df[col] = df[col].where(df[col].isin(top), "Other").fillna("Other")
    return df

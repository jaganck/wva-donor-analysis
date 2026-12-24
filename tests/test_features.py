"""Tests for stage 2, building the donor level modelling frame."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from wva_donors import config as cfg
from wva_donors import features

ID = cfg.ID_COL


def _donations(rows: list[tuple[str, str, float]], channel: str = "Direct Mail") -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=[ID, "Fulfilment_Date", "Total_Paid"])
    df["Fulfilment_Date"] = pd.to_datetime(df["Fulfilment_Date"])
    df["Attribution_Channel"] = channel
    df["Product_Category"] = "General Donation"
    df["Age_At_Acquisition"] = 40.0
    return df


def _frames(donations: pd.DataFrame, ongoing: pd.DataFrame | None = None) -> dict:
    ids = donations[ID].unique()
    demo = pd.DataFrame(
        {
            ID: ids,
            "Age_At_Joining_WVA": np.nan,
            "Address_State": "VIC",
            "Helix_Community": "Mainstream Families",
        }
    )
    if ongoing is None:
        ongoing = pd.DataFrame(
            {ID: pd.Series(dtype=str), "Fulfilment_Date": pd.Series(dtype="datetime64[ns]")}
        )
    return {"donations": donations, "demographics": demo, "ongoing": ongoing}


class TestFirstAndSecondGift:
    def test_dates_and_amount(self):
        don = _donations(
            [
                ("a", "2021-03-01", 80.0),
                ("a", "2020-01-01", 20.0),
                ("a", "2022-06-01", 10.0),
                ("b", "2019-05-05", 35.0),
            ]
        )
        out = features.first_and_second_gift(don)
        assert out.loc["a", "first_gift_date"] == pd.Timestamp("2020-01-01")
        assert out.loc["a", "first_gift_amount"] == 20.0
        assert out.loc["a", "second_gift_date"] == pd.Timestamp("2021-03-01")
        assert pd.isna(out.loc["b", "second_gift_date"])

    def test_matches_a_plain_reference_on_the_sample(self, frames):
        don = frames["donations"]
        out = features.first_and_second_gift(don)

        def second(s: pd.Series):
            vals = s.sort_values().to_numpy()
            return vals[1] if len(vals) > 1 else pd.NaT

        ref = don.groupby(ID)["Fulfilment_Date"].apply(second)
        pd.testing.assert_series_equal(
            out["second_gift_date"], ref.rename("second_gift_date"), check_dtype=False
        )

    def test_same_day_gifts_count_as_second_gift(self):
        don = _donations([("a", "2021-03-01", 5.0), ("a", "2021-03-01", 9.0)])
        out = features.add_target(features.first_and_second_gift(don))
        assert out.loc["a", "gap_days"] == 0
        assert out.loc["a", cfg.TARGET] == 1


@pytest.mark.parametrize(
    ("second", "expected"),
    [("2022-01-01", 1), ("2021-12-31", 1), ("2022-01-02", 0), (None, 0)],
)
def test_target_window_edges(second, expected):
    # 2020-01-02 + 730 days = 2022-01-01, the last day inside the window.
    gifts = pd.DataFrame(
        {
            "first_gift_date": [pd.Timestamp("2020-01-02")],
            "second_gift_date": [pd.Timestamp(second) if second else pd.NaT],
        }
    )
    assert features.add_target(gifts)[cfg.TARGET].item() == expected


def test_already_regular_donors_are_removed():
    don = _donations(
        [("a", "2021-01-01", 10.0), ("b", "2021-01-01", 10.0), ("c", "2021-01-01", 10.0)]
    )
    ongoing = pd.DataFrame(
        {
            ID: ["a", "a", "b"],
            # a started regular giving before its first gift, b only after.
            "Fulfilment_Date": pd.to_datetime(["2022-01-01", "2020-06-01", "2021-02-01"]),
        }
    )
    feat, report = features.build_modelling_frame(_frames(don, ongoing))
    assert sorted(feat[ID]) == ["b", "c"]
    assert report["donors_dropped_already_regular"] == 1
    assert report["donors_total"] == 3
    assert report["donors_modelled"] == 2


def test_regular_start_on_first_gift_day_counts_as_already_regular():
    don = _donations([("a", "2021-01-01", 10.0)])
    ongoing = pd.DataFrame({ID: ["a"], "Fulfilment_Date": pd.to_datetime(["2021-01-01"])})
    mask = features.already_regular_mask(features.first_and_second_gift(don), ongoing)
    assert mask.loc["a"]


def test_features_known_at_first_gift():
    don = _donations([("a", "2021-12-10", 120.0), ("a", "2022-03-01", 500.0)], channel="Website")
    don.loc[1, "Attribution_Channel"] = "Direct Mail"  # later gift, different channel
    feat, _ = features.build_modelling_frame(_frames(don))
    row = feat.set_index(ID).loc["a"]
    assert row["Attribution_Channel"] == "Website"
    assert row["first_gift_amount"] == 120.0
    assert row["first_gift_month"] == 12
    assert row["first_gift_band"] == "101-250"
    # demographics age is missing, so the age at the first gift fills it
    assert row["age"] == 40
    assert row["age_recorded"] == 1


def test_impossible_age_is_missing_and_flagged():
    don = _donations([("a", "2021-01-01", 10.0)])
    don["Age_At_Acquisition"] = 140.0
    feat, _ = features.build_modelling_frame(_frames(don))
    assert pd.isna(feat["age"].item())
    assert feat["age_recorded"].item() == 0


@pytest.mark.parametrize(
    ("amount", "band"),
    [
        (5, "<=20"),
        (20, "<=20"),
        (20.01, "21-50"),
        (50, "21-50"),
        (100, "51-100"),
        (250, "101-250"),
        (251, "250+"),
    ],
)
def test_gift_bands(amount, band):
    assert features.gift_band(pd.Series([amount])).item() == band


def test_reduce_categories_folds_rare_and_missing_levels():
    df = pd.DataFrame({"c": ["a"] * 5 + ["b"] * 3 + ["c"] + [None]})
    out = features.reduce_categories(df, ["c"], top_n=2)
    assert out["c"].tolist() == ["a"] * 5 + ["b"] * 3 + ["Other", "Other"]
    assert df["c"].iloc[-1] is None  # input untouched


class TestOnSample:
    def test_one_row_per_donor_with_all_model_columns(self, modelling):
        feat, report = modelling
        assert feat[ID].is_unique
        for col in [*cfg.NUMERIC_FEATURES, *cfg.CATEGORICAL_FEATURES, cfg.TARGET]:
            assert col in feat.columns
        assert report["donors_modelled"] == len(feat)
        assert (
            report["donors_total"]
            == report["donors_modelled"] + report["donors_dropped_already_regular"]
        )
        assert 0 < report["repeat_rate"] < 1

    def test_no_feature_comes_from_after_the_first_gift(self, modelling):
        feat, _ = modelling
        # The target is the only thing allowed to look past the first gift.
        later = feat["second_gift_date"].notna()
        assert (feat.loc[later, "second_gift_date"] >= feat.loc[later, "first_gift_date"]).all()
        assert feat["first_gift_month"].between(1, 12).all()

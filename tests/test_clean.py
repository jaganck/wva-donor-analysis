"""Tests for stage 1, cleaning the raw tables."""

from __future__ import annotations

import pandas as pd
import pytest

from wva_donors import clean
from wva_donors import config as cfg
from wva_donors.clean import DEMOGRAPHIC_COLS, DONATION_COLS

DON_HEADER = ",".join(DONATION_COLS)


def _donation(
    sid: str = "101",
    date: str = "2021-05-01",
    amount: str = "50.00",
    channel: str = "Direct Mail",
    product: str = "General Donation",
    campaign: str = "Appeal",
    activity: str = "Pack A",
    age: str = "45",
) -> str:
    left = [sid, "K1", date, amount, channel, product, "P1", "Gift", "2021", "11"]
    right = ["Fundraising", "Acquisition", "One Off", age]
    return ",".join([*left, campaign, activity, *right])


class TestSplitFixedWidthRow:
    def test_plain_row_is_unchanged(self):
        assert clean.split_fixed_width_row("a,b,c,d,e", 2, 2, 1) == ["a", "b", "c", "d", "e"]

    def test_extra_commas_fold_into_single_text_column(self):
        row = clean.split_fixed_width_row("a,b,Healthy, Wealthy and Wise,d,e", 2, 2, 1)
        assert row == ["a", "b", "Healthy, Wealthy and Wise", "d", "e"]

    def test_two_text_columns_first_takes_first_piece(self):
        row = clean.split_fixed_width_row("a,Hunger Crisis, East Africa,Pack A,z\r\n", 1, 1, 2)
        assert row == ["a", "Hunger Crisis", " East Africa,Pack A", "z"]

    def test_short_row_returns_none(self):
        assert clean.split_fixed_width_row("a,b", 2, 2, 1) is None

    def test_line_ending_is_stripped_from_last_field(self):
        assert clean.split_fixed_width_row("a,b,c\r\n", 1, 1, 1) == ["a", "b", "c"]


class TestDonations:
    def test_rows_with_commas_in_free_text_are_kept(self, write_text):
        text = "\r\n".join(
            [
                DON_HEADER,
                _donation("1"),
                _donation("2", campaign="Hunger Crisis, East Africa"),
                _donation("3", activity="Stand, Chadstone, Weekend"),
            ]
        )
        df = clean.clean_donations(write_text("don.txt", text + "\r\n"))
        assert list(df[cfg.ID_COL]) == ["1", "2", "3"]
        assert df["Age_At_Acquisition"].tolist() == [45, 45, 45]
        assert df.loc[df[cfg.ID_COL] == "3", "Activity_Name"].item() == "Stand, Chadstone, Weekend"
        assert df["Attribution_Channel"].eq("Direct Mail").all()

    def test_bouncebacks_and_unusable_rows_are_dropped(self, write_text):
        text = "\n".join(
            [
                DON_HEADER,
                _donation("1"),
                _donation("2", product="Bounceback"),
                _donation("3", product="BOUNCEBACK"),
                _donation("4", date="not a date"),
                _donation("5", amount=""),
                "6,too,few,fields",
            ]
        )
        df = clean.clean_donations(write_text("don.txt", text))
        assert df[cfg.ID_COL].tolist() == ["1"]

    def test_types(self, write_text):
        text = "\n".join([DON_HEADER, _donation(" 0042 ", age="")])
        df = clean.clean_donations(write_text("don.txt", text))
        assert df[cfg.ID_COL].item() == "0042"
        assert pd.api.types.is_datetime64_any_dtype(df["Fulfilment_Date"])
        assert df["Total_Paid"].item() == 50.0
        assert pd.isna(df["Age_At_Acquisition"].item())

    def test_cp1252_characters_survive(self, write_text):
        text = "\n".join([DON_HEADER, _donation(campaign="Caf\u00e9 \u2013 Appeal")])
        df = clean.clean_donations(write_text("don.txt", text, encoding="cp1252"))
        assert df["Campaign_Name"].item() == "Caf\u00e9 \u2013 Appeal"


class TestDemographics:
    @staticmethod
    def _row(sid: str, joined: str = "2020-01-01", age: str = "40", persona: str = "Busy") -> str:
        values = [sid, joined, age, "3150", "Glen Waverley", "VIC", "Australia", "S", "R", "G"]
        return ",".join([*values, "Mainstream Families", persona, "Lewers A", "2020", "7"])

    def _write(self, write_text, rows: list[str]):
        text = "\r\n".join([",".join(DEMOGRAPHIC_COLS), *rows]) + "\r\n"
        return write_text("demo.txt", text, encoding="utf-16")

    def test_reads_utf16_and_keeps_persona_commas(self, write_text):
        path = self._write(write_text, [self._row("1", persona="Healthy, Wealthy and Wise")])
        df = clean.clean_demographics(path)
        assert df["Helix_Persona"].item() == "Healthy, Wealthy and Wise"
        assert df["Lewers_Segment_Description"].item() == "Lewers A"
        assert df["Address_State"].item() == "VIC"

    def test_placeholder_join_date_becomes_missing(self, write_text):
        path = self._write(write_text, [self._row("1", joined="1975-11-30"), self._row("2")])
        df = clean.clean_demographics(path).set_index(cfg.ID_COL)
        assert pd.isna(df.loc["1", "Date_Joined_WVA_Database"])
        assert df.loc["2", "Date_Joined_WVA_Database"] == pd.Timestamp("2020-01-01")

    @pytest.mark.parametrize(
        ("age", "expected"), [("4", None), ("150", None), ("", None), ("37", 37)]
    )
    def test_impossible_ages_become_missing(self, write_text, age, expected):
        df = clean.clean_demographics(self._write(write_text, [self._row("1", age=age)]))
        value = df["Age_At_Joining_WVA"].item()
        assert (pd.isna(value) and expected is None) or value == expected

    def test_duplicate_donors_keep_first_row(self, write_text):
        path = self._write(write_text, [self._row("1", age="30"), self._row("1", age="60")])
        df = clean.clean_demographics(path)
        assert len(df) == 1
        assert df["Age_At_Joining_WVA"].item() == 30


def test_ongoing_keeps_long_rows_cut_to_width(write_text):
    text = (
        "Deakin_Supporter_ID,Fulfilment_Date,Fulfilment_Ended_Date,Closure_Date,Total_Paid\r\n"
        "1,2020-01-01,,,30.00\r\n"
        "2,2020-02-01,,,30,00,Stray,Commas\r\n"
        "3,bad,2021-01-01,,45\r\n"
    )
    df = clean.clean_ongoing(write_text("ong.txt", text)).set_index(cfg.ID_COL)
    assert df.index.tolist() == ["1", "2", "3"]
    # Fields before the stray commas are read as normal.
    assert df.loc["2", "Fulfilment_Date"] == pd.Timestamp("2020-02-01")
    assert pd.isna(df.loc["3", "Fulfilment_Date"])
    assert df["Total_Paid"].tolist() == [30.0, 30.0, 45.0]


def test_comms_drop_rows_without_a_date(write_text):
    text = "Deakin_Supporter_ID,Comm_ID,Comm_Sent_Date\n1,C1,2021-02-01\n2,C2,\n3,C3,2021-03-04\n"
    df = clean.clean_comms_sent(write_text("sent.txt", text))
    assert df[cfg.ID_COL].tolist() == ["1", "3"]


def test_comms_clicked_uses_its_own_date_column(write_text):
    text = "Deakin_Supporter_ID,Comm_ID,Comm_Clicked_Date\n1,C1,2021-02-01\n"
    df = clean.clean_comms_clicked(write_text("clicked.txt", text))
    assert df["Comm_Clicked_Date"].item() == pd.Timestamp("2021-02-01")


def test_portal_trims_placeholder_dates_before_dedup(write_text):
    text = (
        "Deakin_Supporter_ID,Registered_Datetime,LoggedIn_Datetime\n"
        "1,1900-01-01 00:00:00,2021-01-05 10:00:00\n"
        "1,,2021-01-05 10:00:00\n"
        "2,2021-01-01 09:00:00,2021-01-02 09:00:00\n"
        "2,2021-01-01 09:00:00,2021-01-02 09:00:00\n"
    )
    df = clean.clean_portal(write_text("portal.txt", text))
    assert len(df) == 2
    assert df.loc[df[cfg.ID_COL] == "1", "Registered_Datetime"].isna().all()


class TestCleanAll:
    def test_cleans_every_table_of_the_sample(self, frames):
        assert set(frames) == set(clean.CLEANERS)
        for name, df in frames.items():
            assert len(df) > 0, name
            assert df[cfg.ID_COL].map(type).eq(str).all(), name

    def test_sample_quirks_are_handled(self, frames, sample_paths):
        raw_lines = sample_paths.raw_file("donations").read_text(encoding="cp1252").splitlines()
        # Every good row survives: only bouncebacks and the two broken rows go.
        bouncebacks = sum(",Bounceback," in line for line in raw_lines)
        assert len(frames["donations"]) == len(raw_lines) - 1 - bouncebacks - 2
        assert not frames["donations"]["Product_Category"].str.lower().eq("bounceback").any()
        assert frames["demographics"][cfg.ID_COL].is_unique

    def test_write_then_reload_round_trips(self, sample_paths, tmp_path):
        from wva_donors.config import Paths

        paths = Paths(raw_dir=sample_paths.raw_dir, clean_dir=tmp_path, out_dir=tmp_path)
        assert not clean.has_cleaned(paths)
        written = clean.clean_all(paths, write=True)
        assert clean.has_cleaned(paths)
        reloaded = clean.load_cleaned(paths)
        for name in clean.CACHED_TABLES:
            assert len(reloaded[name]) == len(written[name])
            assert reloaded[name][cfg.ID_COL].tolist() == written[name][cfg.ID_COL].tolist()
        assert pd.api.types.is_datetime64_any_dtype(reloaded["donations"]["Fulfilment_Date"])

    def test_missing_raw_files_give_a_clear_error(self, tmp_path):
        from wva_donors.config import Paths

        paths = Paths(raw_dir=tmp_path / "nope", clean_dir=tmp_path, out_dir=tmp_path)
        with pytest.raises(FileNotFoundError, match=r"data/README\.md"):
            clean.clean_all(paths)

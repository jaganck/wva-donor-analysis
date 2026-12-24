"""Make a small, fully made up dataset shaped like the six real extracts.

The real supporter data is private and never leaves World Vision. This module
writes six files with the same names, columns, encodings and quirks the
cleaning code was built to handle, so the tests, the CI run and the
walkthrough notebook can exercise every stage without it.

Every name, ID, date and amount here is random. The repeat rates are loosely
shaped like the real pattern (Direct Mail donors come back far more often
than Website donors) so the models have something to learn, but no number
from a run on this data says anything about World Vision donors.

The quirks reproduced on purpose:

* demographics is UTF-16, the other five files are Windows-1252
* unquoted commas inside campaign, activity and Helix persona text
* placeholder dates (1975-11-30 in demographics, 1900-01-01 in portal)
* bounceback rows, unparseable dates and out of range ages
* duplicated demographics and portal rows, and ongoing rows with stray commas

Usage::

    wva-sample-data --out data/sample --donors 3000 --seed 7
"""

from __future__ import annotations

import argparse
import csv
import io
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from wva_donors import config as cfg
from wva_donors.clean import DEMOGRAPHIC_COLS, DONATION_COLS

# Channel: (share of donors, chance of a second gift, mean days to it).
CHANNELS: dict[str, tuple[float, float, float]] = {
    "Direct Mail": (0.18, 0.80, 220.0),
    "Website": (0.32, 0.36, 700.0),
    "Retail Stand Internal": (0.12, 0.30, 650.0),
    "Legacy": (0.14, 0.45, 500.0),
    "Events Internal": (0.12, 0.62, 330.0),
    "CC Inbound Internal": (0.12, 0.58, 360.0),
}
PRODUCTS = ["Emergency Appeal", "Christmas Gifts", "General Donation", "Child Rescue"]
STATES = ["VIC", "NSW", "QLD", "WA", "SA", "TAS", "ACT", "NT"]
HELIX_COMMUNITIES = [
    "Leading Lifestyles",
    "Metro Multiculture",
    "Mainstream Families",
    "Senior Sanctuary",
    "Today's Families",
]
# Personas with unquoted commas break a plain csv read, as in the real file.
HELIX_PERSONAS = ["Healthy, Wealthy and Wise", "Busy Balancers", "Rural, Remote and Ready"]
CAMPAIGNS = ["Christmas Appeal 2023", "Hunger Crisis, East Africa", "Tax Time Appeal"]
ACTIVITIES = ["Mail Pack A", "Email, Second Send", "Stand, Chadstone, Weekend"]

FIRST_GIFT_START = pd.Timestamp("2016-07-01")
FIRST_GIFT_END = pd.Timestamp("2025-12-31")


@dataclass(frozen=True)
class SampleSpec:
    """Settings for one synthetic dataset."""

    n_donors: int = 3000
    seed: int = 7
    regular_before_share: float = 0.2  # donors already on regular giving
    regular_after_share: float = 0.08  # donors who start regular giving later


def _days(n: int | np.integer) -> pd.Timedelta:
    """A whole number of days as a Timedelta with an explicit unit.

    ``pd.Timedelta(days=n)`` leaves the unit generic, which newer numpy warns
    about and will eventually reject. Passing the unit directly avoids that.
    Accepts a numpy integer too, since the callers often index with one.
    """
    return pd.Timedelta(int(n), unit="D")


def _dates(rng: np.random.Generator, n: int) -> list[pd.Timestamp]:
    """Random first gift dates, as a list of pandas Timestamps.

    Returning Timestamps (not a DatetimeIndex, whose elements come back as numpy
    datetime64) keeps every ``first_date[i] + _days(...)`` below predictable.
    """
    span = (FIRST_GIFT_END - FIRST_GIFT_START).days
    offsets = rng.integers(0, span, size=n)
    return [FIRST_GIFT_START + _days(int(d)) for d in offsets]


def _iso(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y-%m-%d")


def _write_rows(path: Path, header: Sequence[str], rows: list[list[str]], encoding: str) -> None:
    """Write raw comma joined lines with CRLF endings, no quoting at all.

    The real extracts were exported without quoting, which is exactly what
    produces the comma problems, so the writer copies that.
    """
    lines = [",".join(header)] + [",".join(r) for r in rows]
    path.write_text("\r\n".join(lines) + "\r\n", encoding=encoding, newline="")


def _write_frame(path: Path, df: pd.DataFrame, encoding: str) -> None:
    buf = io.StringIO()
    df.to_csv(buf, index=False, lineterminator="\r\n", quoting=csv.QUOTE_MINIMAL)
    path.write_text(buf.getvalue(), encoding=encoding, newline="")


def make_sample(out_dir: Path, spec: SampleSpec | None = None) -> dict[str, Path]:
    """Write the six synthetic raw files into ``out_dir``.

    Args:
        out_dir: Folder to write into (created if needed).
        spec: Size and seed. The same spec always gives the same files.

    Returns:
        The written file paths keyed by table name.
    """
    spec = spec or SampleSpec()
    rng = np.random.default_rng(spec.seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = spec.n_donors

    ids = np.arange(100_001, 100_001 + n)
    names = list(CHANNELS)
    weights = np.array([CHANNELS[c][0] for c in names])
    channel = rng.choice(names, size=n, p=weights / weights.sum())
    first_date = _dates(rng, n)
    first_amt = np.round(np.exp(rng.normal(3.6, 0.9, size=n)), 2)
    age = rng.normal(52, 16, size=n).round()

    # ----- One off donations ------------------------------------------------
    don_rows: list[list[str]] = []

    def gift(i: int, date: pd.Timestamp, amount: float, product: str) -> None:
        campaign = CAMPAIGNS[rng.integers(len(CAMPAIGNS))]
        activity = ACTIVITIES[rng.integers(len(ACTIVITIES))]
        age_txt = "" if rng.random() < 0.15 else str(int(age[i]))
        don_rows.append(
            [
                str(ids[i]),
                f"K{rng.integers(1_000_000):07d}",
                _iso(date),
                f"{amount:.2f}",
                channel[i],
                product,
                f"P{rng.integers(100):03d}",
                "Gift",
                str(date.year if date.month < 7 else date.year + 1),
                str((date.month + 5) % 12 + 1),
                campaign,
                activity,
                "Fundraising",
                "Supporter Acquisition",
                "One Off",
                age_txt,
            ]
        )

    for i in range(n):
        gift(i, first_date[i], first_amt[i], PRODUCTS[rng.integers(len(PRODUCTS))])
        _, p_repeat, mean_gap = CHANNELS[channel[i]]
        # Bigger first gifts and older donors come back a little more often.
        p = np.clip(p_repeat + 0.04 * (first_amt[i] > 100) + 0.03 * (age[i] > 60), 0, 0.95)
        if rng.random() < p:
            gap = max(1, int(rng.exponential(mean_gap)))
            second = first_date[i] + _days(gap)
            if second < cfg.EXTRACT_DATE:
                gift(i, second, float(rng.choice([25, 50, 100])), "General Donation")
                if rng.random() < 0.3:
                    third = second + _days(rng.integers(30, 400))
                    if third < cfg.EXTRACT_DATE:
                        gift(i, third, 50.0, "General Donation")

    # Rows the cleaner must drop: bouncebacks, a bad date and a missing amount.
    for i in rng.choice(n, size=max(3, n // 50), replace=False):
        gift(int(i), first_date[i] - _days(3), 0.0, "Bounceback")
    shuffled = [don_rows[k] for k in rng.permutation(len(don_rows))]
    # Two rows with an unusable date and amount go last, so they never sit in
    # the first row pandas uses to infer the date format.
    don_rows.clear()
    gift(0, first_date[0], 10.0, "General Donation")
    don_rows[-1][2] = "not a date"
    gift(1, first_date[1], 10.0, "General Donation")
    don_rows[-1][3] = ""
    _write_rows(
        out_dir / cfg.RAW_FILENAMES["donations"],
        DONATION_COLS,
        shuffled + don_rows,
        cfg.RAW_ENCODING["donations"],
    )

    # ----- Ongoing commitments ----------------------------------------------
    draw = rng.random(n)
    before = draw < spec.regular_before_share
    after = (draw >= spec.regular_before_share) & (
        draw < spec.regular_before_share + spec.regular_after_share
    )
    ong_rows = []
    for idx in np.flatnonzero(before | after):
        i = int(idx)
        offset = -int(rng.integers(30, 1500)) if before[i] else int(rng.integers(30, 600))
        start = first_date[i] + _days(offset)
        ended = start + _days(rng.integers(90, 1500))
        ong_rows.append(
            {
                "Deakin_Supporter_ID": ids[i],
                "DMRT_Commitment_Key": f"R{rng.integers(1_000_000):07d}",
                "Fulfilment_Date": _iso(start),
                "Fulfilment_Ended_Date": _iso(ended) if ended < cfg.EXTRACT_DATE else "",
                "Closure_Date": "",
                "Total_Paid": f"{rng.choice([30, 45, 60]):.2f}",
                "Product_Category": "Child Sponsorship",
            }
        )
    ongoing = pd.DataFrame(ong_rows)
    ong_path = out_dir / cfg.RAW_FILENAMES["ongoing"]
    _write_frame(ong_path, ongoing, cfg.RAW_ENCODING["ongoing"])
    # Two rows with stray commas, like the real file. The cleaner cuts them to width.
    with ong_path.open("a", encoding=cfg.RAW_ENCODING["ongoing"], newline="") as fh:
        fh.write("999999,R0000000,2020-01-01,,,30.00,Child,Sponsorship,Extra\r\n")
        fh.write("999998,R0000001,2020-01-01,,,30.00,Bad,Row,With,Commas\r\n")

    # ----- Demographics (UTF-16) --------------------------------------------
    demo_rows = []
    for i in range(n):
        if rng.random() < 0.05:
            continue  # some donors have no demographics row
        joined = first_date[i] - _days(rng.integers(0, 30))
        joined_txt = "1975-11-30" if rng.random() < 0.05 else _iso(joined)
        roll = rng.random()
        age_txt = (
            ""
            if roll < 0.2
            else ("4" if roll < 0.22 else ("150" if roll < 0.24 else str(int(age[i]))))
        )
        demo_rows.append(
            [
                str(ids[i]),
                joined_txt,
                age_txt,
                str(rng.integers(3000, 7000)),
                "Suburb",
                STATES[rng.integers(len(STATES))],
                "Australia",
                "Supporter",
                "Retention",
                "General",
                HELIX_COMMUNITIES[rng.integers(len(HELIX_COMMUNITIES))],
                HELIX_PERSONAS[rng.integers(len(HELIX_PERSONAS))],
                "Lewers A",
                str(joined.year),
                str(joined.month),
            ]
        )
    demo_rows.append(list(demo_rows[0]))  # a duplicate donor row
    _write_rows(
        out_dir / cfg.RAW_FILENAMES["demographics"],
        DEMOGRAPHIC_COLS,
        demo_rows,
        cfg.RAW_ENCODING["demographics"],
    )

    # ----- Comms sent and clicked -------------------------------------------
    n_sent = n * 3
    sent_idx = rng.integers(0, n, size=n_sent)
    sent_dates = [_iso(first_date[int(i)] + _days(rng.integers(1, 700))) for i in sent_idx]
    sent_dates[5] = "31/31/2020"  # an unparseable date the cleaner drops
    sent = pd.DataFrame(
        {
            "Deakin_Supporter_ID": ids[sent_idx],
            "Comm_ID": [f"C{k:06d}" for k in range(n_sent)],
            "Comm_Channel": rng.choice(["Email", "Mail"], size=n_sent),
            "Comm_Sent_Date": sent_dates,
        }
    )
    _write_frame(out_dir / cfg.RAW_FILENAMES["comms_sent"], sent, cfg.RAW_ENCODING["comms_sent"])

    clicked = sent.sample(frac=0.15, random_state=spec.seed).iloc[1:]
    clicked = pd.DataFrame(
        {
            "Deakin_Supporter_ID": clicked["Deakin_Supporter_ID"],
            "Comm_ID": clicked["Comm_ID"],
            "Comm_Clicked_Date": clicked["Comm_Sent_Date"],
        }
    )
    _write_frame(
        out_dir / cfg.RAW_FILENAMES["comms_clicked"], clicked, cfg.RAW_ENCODING["comms_clicked"]
    )

    # ----- Portal engagement ------------------------------------------------
    portal_idx = rng.choice(n, size=n // 5, replace=False)
    portal = pd.DataFrame(
        {
            "Deakin_Supporter_ID": ids[portal_idx],
            "Registered_Datetime": [
                "1900-01-01 00:00:00"
                if rng.random() < 0.1
                else f"{_iso(first_date[int(i)] + _days(5))} 10:15:00"
                for i in portal_idx
            ],
            "LoggedIn_Datetime": [
                f"{_iso(first_date[int(i)] + _days(40))} 19:30:00" for i in portal_idx
            ],
        }
    )
    portal = pd.concat([portal, portal.iloc[:5]], ignore_index=True)  # exact duplicates
    _write_frame(out_dir / cfg.RAW_FILENAMES["portal"], portal, cfg.RAW_ENCODING["portal"])

    return {table: out_dir / name for table, name in cfg.RAW_FILENAMES.items()}


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``wva-sample-data`` command."""
    ap = argparse.ArgumentParser(description="Write a made up sample of the six raw tables.")
    ap.add_argument("--out", type=Path, default=Path("data") / "sample")
    ap.add_argument("--donors", type=int, default=SampleSpec.n_donors)
    ap.add_argument("--seed", type=int, default=SampleSpec.seed)
    args = ap.parse_args(argv)
    written = make_sample(args.out, SampleSpec(n_donors=args.donors, seed=args.seed))
    for table, path in written.items():
        print(f"  {table:<14} {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

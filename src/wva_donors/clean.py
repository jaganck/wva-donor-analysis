"""Stage 1: read the six raw tables and return tidy pandas frames.

Each table has its own function so the rules for it are easy to find and test.
The shared ideas are:

* supporter IDs are forced to string everywhere, so joins never silently fail
  because one table read the ID as a number and another as text
* dates and numbers are parsed with ``errors="coerce"``, so a bad cell becomes
  a missing value instead of crashing the read
* obvious placeholder dates (a blank exported as 1975-11-30 or 1900-01-01) are
  turned into missing values
* rows that are not real donations (bouncebacks) are dropped
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from wva_donors import config as cfg
from wva_donors.config import Paths

log = logging.getLogger(__name__)

# Column layout of the donations extract. The first ten columns hold no free
# text, so they are stable when counted from the left. Campaign and activity
# names are free text and may hold unquoted commas. The last four columns are
# stable when counted from the right.
DONATION_LEFT_COLS: tuple[str, ...] = (
    "Deakin_Supporter_ID",
    "DMRT_Commitment_Key",
    "Fulfilment_Date",
    "Total_Paid",
    "Attribution_Channel",
    "Product_Category",
    "Product_Code",
    "Catalogue_Item_Description",
    "Acquisition_FY",
    "Acquisition_FM",
)
DONATION_TEXT_COLS: tuple[str, ...] = ("Campaign_Name", "Activity_Name")
DONATION_RIGHT_COLS: tuple[str, ...] = (
    "Acquisition_Segment_Business_Unit",
    "Acquisition_Segment_Team",
    "Acquisition_Segment_Sub_Team",
    "Age_At_Acquisition",
)
DONATION_COLS: tuple[str, ...] = DONATION_LEFT_COLS + DONATION_TEXT_COLS + DONATION_RIGHT_COLS

# Column layout of the demographics extract. Columns 1 to 11 are stable from
# the left, Helix_Persona is free text, and the last three are stable from the
# right.
DEMOGRAPHIC_COLS: tuple[str, ...] = (
    "Deakin_Supporter_ID",
    "Date_Joined_WVA_Database",
    "Age_At_Joining_WVA",
    "Address_Postcode",
    "Address_Suburb",
    "Address_State",
    "Address_Country",
    "Current_Segment_Business_Unit",
    "Current_Segment_Team",
    "Current_Segment_Sub_Team",
    "Helix_Community",
    "Helix_Persona",
    "Lewers_Segment_Description",
    "Joined_WVA_FY",
    "Joined_WVA_FM",
)


# ----------------------------------------------------------------------------
# Shared helpers
# ----------------------------------------------------------------------------
def ids_to_string(df: pd.DataFrame) -> pd.DataFrame:
    """Force the supporter ID to a clean string so every table joins cleanly."""
    df[cfg.ID_COL] = df[cfg.ID_COL].astype(str).str.strip()
    return df


def split_fixed_width_row(line: str, n_left: int, n_right: int, n_text: int) -> list[str] | None:
    """Split one comma separated line whose free text fields may hold commas.

    The ``n_left`` fields at the start and the ``n_right`` fields at the end
    are taken by position. Whatever sits between them belongs to ``n_text``
    free text columns. When there are more pieces than text columns, the
    first text column takes the first piece and the last text column gets the
    rest joined back with commas.

    Args:
        line: One raw line, with or without its line ending.
        n_left: Number of stable fields counted from the left.
        n_right: Number of stable fields counted from the right.
        n_text: Number of free text fields in the middle (1 or 2).

    Returns:
        The fields, exactly ``n_left + n_text + n_right`` long, or ``None``
        when the line has too few fields to be usable.
    """
    parts = line.rstrip("\r\n").split(",")
    if len(parts) < n_left + n_text + n_right:
        return None
    left = parts[:n_left]
    tail = parts[len(parts) - n_right :]
    middle = parts[n_left : len(parts) - n_right]
    text = [",".join(middle)] if n_text == 1 else [middle[0], ",".join(middle[1:])]
    return left + text + tail


def _read_by_position(
    path: Path,
    encoding: str,
    columns: tuple[str, ...],
    n_left: int,
    n_right: int,
    errors: str = "strict",
) -> pd.DataFrame:
    """Read a file line by line, splitting each row by column position."""
    n_text = len(columns) - n_left - n_right
    rows: list[list[str]] = []
    skipped = 0
    with Path(path).open(encoding=encoding, errors=errors) as fh:
        next(fh, None)  # header line
        for line in fh:
            row = split_fixed_width_row(line, n_left, n_right, n_text)
            if row is None:
                skipped += 1
                continue
            rows.append(row)
    if skipped:
        log.debug("%s: skipped %d rows with too few fields", Path(path).name, skipped)
    return pd.DataFrame(rows, columns=list(columns))


def _read_csv_skip_bad(path: Path, encoding: str) -> pd.DataFrame:
    """Plain csv read that tolerates the rare malformed row.

    Rows with too many fields are kept and cut to the header's width, and
    rows the parser cannot read at all are skipped.
    """
    with warnings.catch_warnings():
        # Cutting long rows is deliberate, so hide pandas' length warning.
        warnings.simplefilter("ignore", category=pd.errors.ParserWarning)
        return pd.read_csv(
            path,
            encoding=encoding,
            sep=",",
            engine="python",
            on_bad_lines="skip",
            index_col=False,
        )


# ----------------------------------------------------------------------------
# One function per table
# ----------------------------------------------------------------------------
def read_donations_raw(path: Path, encoding: str = cfg.RAW_ENCODING["donations"]) -> pd.DataFrame:
    """Read the one off donations file without losing the messy rows.

    About 5% of rows have unquoted commas inside the free text
    ``Campaign_Name`` and ``Activity_Name`` fields, which breaks a plain csv
    read. Every column we actually use sits at a fixed position counted from
    the start (ID, date, amount, channel, product category) or from the end
    (age), so each line is split by position and the extra commas are folded
    back into the two text columns. This recovers every row instead of
    dropping the messy 5%.
    """
    return _read_by_position(
        path,
        encoding,
        DONATION_COLS,
        n_left=len(DONATION_LEFT_COLS),
        n_right=len(DONATION_RIGHT_COLS),
        errors="replace",
    )


def clean_donations(path: Path, encoding: str = cfg.RAW_ENCODING["donations"]) -> pd.DataFrame:
    """Clean the one off donations table: one row per gift, the core table."""
    df = ids_to_string(read_donations_raw(path, encoding))

    df["Fulfilment_Date"] = pd.to_datetime(df["Fulfilment_Date"], errors="coerce")
    df["Total_Paid"] = pd.to_numeric(df["Total_Paid"], errors="coerce")
    df["Age_At_Acquisition"] = pd.to_numeric(df["Age_At_Acquisition"], errors="coerce")

    # Drop bouncebacks: returned mail, not a gift.
    category = df["Product_Category"].astype(str).str.lower()
    df = df[~category.isin(cfg.EXCLUDE_PRODUCT_CATEGORIES)].copy()

    # A gift with no date or no amount cannot be used.
    return df.dropna(subset=["Fulfilment_Date", "Total_Paid"])


def clean_ongoing(path: Path, encoding: str = cfg.RAW_ENCODING["ongoing"]) -> pd.DataFrame:
    """Clean the ongoing (regular giving) commitments table.

    It is used to spot donors who were already regular givers, so they are
    never counted as fresh one off donors. A small number of rows have free
    text fields with embedded commas or line breaks. With ``index_col=False``
    pandas keeps a row that has too many fields and cuts it to the header's
    width, and skips the rare row it cannot parse at all. This touches under
    1% of rows and does not change the donor level dates this table is used
    for.
    """
    df = ids_to_string(_read_csv_skip_bad(path, encoding))
    for col in ("Fulfilment_Date", "Fulfilment_Ended_Date", "Closure_Date"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    df["Total_Paid"] = pd.to_numeric(df["Total_Paid"], errors="coerce")
    return df


def read_demographics_raw(
    path: Path, encoding: str = cfg.RAW_ENCODING["demographics"]
) -> pd.DataFrame:
    """Read the demographics file (UTF-16) without losing the messy rows.

    The ``Helix_Persona`` field holds values like "Healthy, Wealthy and Wise"
    with unquoted commas, which breaks a plain read for about 1% of rows.
    Every column we use sits in columns 1 to 11, which are stable from the
    left, so the line is split by position and the rest folds back into the
    persona column. This keeps all donors instead of dropping the messy 1%.
    """
    return _read_by_position(path, encoding, DEMOGRAPHIC_COLS, n_left=11, n_right=3)


def clean_demographics(
    path: Path, encoding: str = cfg.RAW_ENCODING["demographics"]
) -> pd.DataFrame:
    """Clean the supporter demographics table: one row per donor."""
    df = read_demographics_raw(path, encoding)
    df.columns = [c.strip() for c in df.columns]
    df = ids_to_string(df)

    joined = pd.to_datetime(df["Date_Joined_WVA_Database"], errors="coerce")
    # A blank join date was exported as this placeholder. Treat it as missing.
    df["Date_Joined_WVA_Database"] = joined.mask(joined == cfg.DEMOGRAPHICS_PLACEHOLDER_DATE)

    age = pd.to_numeric(df["Age_At_Joining_WVA"], errors="coerce")
    df["Age_At_Joining_WVA"] = age.mask((age < cfg.MIN_VALID_AGE) | (age > cfg.MAX_VALID_AGE))

    # Keep one row per donor (first wins) in case of duplicates.
    return df.drop_duplicates(subset=[cfg.ID_COL], keep="first")


def _clean_comms(path: Path, encoding: str, date_col: str) -> pd.DataFrame:
    df = ids_to_string(_read_csv_skip_bad(path, encoding))
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    return df.dropna(subset=[date_col])


def clean_comms_sent(path: Path, encoding: str = cfg.RAW_ENCODING["comms_sent"]) -> pd.DataFrame:
    """Clean the emails and mail sent to donors."""
    return _clean_comms(path, encoding, "Comm_Sent_Date")


def clean_comms_clicked(
    path: Path, encoding: str = cfg.RAW_ENCODING["comms_clicked"]
) -> pd.DataFrame:
    """Clean the email clicks table, a sign of engagement."""
    return _clean_comms(path, encoding, "Comm_Clicked_Date")


def clean_portal(path: Path, encoding: str = cfg.RAW_ENCODING["portal"]) -> pd.DataFrame:
    """Clean portal registrations and logins: trim placeholder dates, then dedup."""
    df = ids_to_string(
        pd.read_csv(path, encoding=encoding, sep=",", index_col=False, low_memory=False)
    )
    for col in ("Registered_Datetime", "LoggedIn_Datetime"):
        stamp = pd.to_datetime(df[col], errors="coerce")
        # A blank exported as 1900-01-01 is not a real timestamp.
        df[col] = stamp.mask(stamp < cfg.PORTAL_MIN_VALID_DATE)

    # Dedup AFTER trimming the placeholder dates, so rows that differ only in a
    # junk date collapse into one.
    return df.drop_duplicates(subset=[cfg.ID_COL, "Registered_Datetime", "LoggedIn_Datetime"])


Cleaner = Callable[[Path, str], pd.DataFrame]

CLEANERS: dict[str, Cleaner] = {
    "donations": clean_donations,
    "ongoing": clean_ongoing,
    "demographics": clean_demographics,
    "comms_sent": clean_comms_sent,
    "comms_clicked": clean_comms_clicked,
    "portal": clean_portal,
}

# Tables the later stages need when reloading cached csvs, and their dates.
CACHED_TABLES: dict[str, tuple[str, ...]] = {
    "donations": ("Fulfilment_Date",),
    "ongoing": ("Fulfilment_Date", "Fulfilment_Ended_Date", "Closure_Date"),
    "demographics": ("Date_Joined_WVA_Database",),
}


def clean_all(paths: Paths, write: bool = True) -> dict[str, pd.DataFrame]:
    """Clean every table, optionally writing each to the clean folder as csv.

    Args:
        paths: Where to find the raw files and where to write the clean ones.
        write: When true, save ``cleaned_<table>.csv`` for each table.

    Returns:
        The cleaned frames keyed by table name.

    Raises:
        FileNotFoundError: If any raw file is missing.
    """
    missing = [str(paths.raw_file(t)) for t in CLEANERS if not paths.raw_file(t).exists()]
    if missing:
        raise FileNotFoundError(
            "Raw data files not found:\n  "
            + "\n  ".join(missing)
            + "\nSee data/README.md, or run with --sample to use the made up sample."
        )

    if write:
        paths.clean_dir.mkdir(parents=True, exist_ok=True)

    frames: dict[str, pd.DataFrame] = {}
    for name, cleaner in CLEANERS.items():
        df = cleaner(paths.raw_file(name), cfg.RAW_ENCODING[name])
        frames[name] = df
        log.info(
            "  %-14s %10s rows   %8s donors", name, f"{len(df):,}", f"{df[cfg.ID_COL].nunique():,}"
        )
        if write:
            df.to_csv(paths.clean_dir / f"cleaned_{name}.csv", index=False)
    return frames


def load_cleaned(paths: Paths) -> dict[str, pd.DataFrame]:
    """Reload the cleaned csvs written by an earlier run.

    Only the tables the later stages use are loaded, and their ID and date
    columns are re typed so they behave exactly like freshly cleaned frames.
    """
    frames: dict[str, pd.DataFrame] = {}
    for name, date_cols in CACHED_TABLES.items():
        df = pd.read_csv(paths.clean_dir / f"cleaned_{name}.csv", low_memory=False)
        df = ids_to_string(df)
        for col in date_cols:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")
        frames[name] = df
    return frames


def has_cleaned(paths: Paths) -> bool:
    """Return true when every cached table the later stages need exists."""
    return all((paths.clean_dir / f"cleaned_{name}.csv").exists() for name in CACHED_TABLES)


__all__ = [
    "CLEANERS",
    "clean_all",
    "clean_comms_clicked",
    "clean_comms_sent",
    "clean_demographics",
    "clean_donations",
    "clean_ongoing",
    "clean_portal",
    "has_cleaned",
    "ids_to_string",
    "load_cleaned",
    "read_demographics_raw",
    "read_donations_raw",
    "split_fixed_width_row",
]

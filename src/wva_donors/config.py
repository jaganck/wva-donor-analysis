"""Central configuration for the donor analysis pipeline.

Everything the pipeline treats as a fixed decision lives here, so there is one
place to look when you want to know what window, what seed or what file the
code is using. Nothing downstream hard codes these values.

Folder locations are held in a small :class:`Paths` object instead of module
level constants. That keeps importing the package free of side effects (no
folders get created just by importing it) and lets the tests and the sample
run point the pipeline at a temporary folder without touching the real
outputs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import pandas as pd

# ----------------------------------------------------------------------------
# Raw input files (the six source tables)
# ----------------------------------------------------------------------------
RAW_FILENAMES: Final[dict[str, str]] = {
    "donations": "One_Off_Donations.txt",
    "ongoing": "Ongoing_Commitments.txt",
    "demographics": "Supporter_Demographics.txt",
    "comms_sent": "Comms_Sent.txt",
    "comms_clicked": "Comms_Clicked.txt",
    "portal": "Portal_Engagement.txt",
}

# Text encodings differ by file. Demographics was exported as UTF-16, the rest
# as Windows-1252. Getting these right is what stops the garbled column names.
RAW_ENCODING: Final[dict[str, str]] = {
    "donations": "cp1252",
    "ongoing": "cp1252",
    "demographics": "utf-16",
    "comms_sent": "cp1252",
    "comms_clicked": "cp1252",
    "portal": "cp1252",
}

# The column that links every table together.
ID_COL: Final = "Deakin_Supporter_ID"

# ----------------------------------------------------------------------------
# Business rules used to define the prediction target
# ----------------------------------------------------------------------------
# A donor is a "repeat donor" if their second one off gift landed within this
# many days of their first gift. 730 days = 24 months. This window was chosen
# after testing 12 months (weaker signal) and checking the gap distribution:
# most second gifts arrive inside two years, so 24 months captures genuine
# repeat behaviour without rewarding gifts that drift in years later.
REPEAT_WINDOW_DAYS: Final = 730

# Product categories that are not real donations and are dropped before any
# counting (a bounceback is a returned mail piece, not a gift).
EXCLUDE_PRODUCT_CATEGORIES: Final = frozenset({"bounceback"})

# Placeholder values the source systems used for a blank date.
DEMOGRAPHICS_PLACEHOLDER_DATE: Final = pd.Timestamp("1975-11-30")
PORTAL_MIN_VALID_DATE: Final = pd.Timestamp("1990-01-01")

# Ages outside this range are data errors, not real ages.
MIN_VALID_AGE: Final = 10
MAX_VALID_AGE: Final = 110

# The dataset was extracted on this date. In the survival analysis a donor's
# observed time runs from their first gift to either their second gift or this
# extract date.
EXTRACT_DATE: Final = pd.Timestamp("2026-03-18")

# First gift size bands (dollars), known at the moment of the gift.
GIFT_BAND_EDGES: Final = (20, 50, 100, 250)
GIFT_BAND_LABELS: Final = ("<=20", "21-50", "51-100", "101-250", "250+")

# ----------------------------------------------------------------------------
# Modelling
# ----------------------------------------------------------------------------
RANDOM_STATE: Final = 42
TEST_SIZE: Final = 0.25  # held out test set, stratified on the target

# Features known at or before the first gift. Nothing here can leak information
# from after the gift we are predicting from.
NUMERIC_FEATURES: Final[list[str]] = [
    "first_gift_amount",
    "age",
    "age_recorded",
    "first_gift_month",
]
CATEGORICAL_FEATURES: Final[list[str]] = [
    "Attribution_Channel",
    "Product_Category",
    "Address_State",
    "Helix_Community",
    "first_gift_band",
]
TARGET: Final = "y"

# For each categorical, keep the N most common levels and fold the rest into
# "Other", so rare one off levels do not blow up the feature space.
TOP_N_CATEGORIES: Final = 8

# XGBoost settings. These are deliberately conservative to keep the model from
# overfitting on the training split.
XGB_PARAMS: Final[dict[str, Any]] = {
    "n_estimators": 300,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "eval_metric": "logloss",
    "random_state": RANDOM_STATE,
}

# LightGBM settings, kept close to the XGBoost ones so the two models are a
# fair comparison rather than one being tuned harder than the other.
LGBM_PARAMS: Final[dict[str, Any]] = {
    "n_estimators": 300,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "random_state": RANDOM_STATE,
    "verbose": -1,
}

# Probability cut off used to turn a score into a yes/no prediction.
DECISION_THRESHOLD: Final = 0.5

# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
# World Vision brand colours, used so every figure looks like one set.
WV_ORANGE: Final = "#E35205"
WV_GOLD: Final = "#F5A623"
WV_GREY: Final = "#4A4A4A"
FIG_DPI: Final = 130

# ----------------------------------------------------------------------------
# Folders
# ----------------------------------------------------------------------------
ROOT_ENV_VAR: Final = "WVA_ROOT"


def project_root() -> Path:
    """Return the project root.

    Uses the ``WVA_ROOT`` environment variable when it is set, otherwise the
    current working directory. Run the pipeline from the repo root and the
    defaults line up with the folders in the repository.
    """
    env = os.environ.get(ROOT_ENV_VAR)
    return Path(env).expanduser().resolve() if env else Path.cwd()


@dataclass(frozen=True)
class Paths:
    """Where the pipeline reads raw data from and writes its results to.

    Attributes:
        raw_dir: Folder holding the six raw extracts.
        clean_dir: Folder for cleaned csvs and the modelling frame.
        out_dir: Folder for ``metrics.json`` and the ``figures`` subfolder.
    """

    raw_dir: Path
    clean_dir: Path
    out_dir: Path

    @classmethod
    def from_root(cls, root: Path | None = None) -> Paths:
        """Build the standard layout (``data/raw``, ``data/clean``, ``outputs``)."""
        root = project_root() if root is None else Path(root)
        return cls(
            raw_dir=root / "data" / "raw",
            clean_dir=root / "data" / "clean",
            out_dir=root / "outputs",
        )

    @property
    def fig_dir(self) -> Path:
        """Folder the charts are saved to."""
        return self.out_dir / "figures"

    @property
    def metrics_file(self) -> Path:
        """Path of the json file holding every headline number."""
        return self.out_dir / "metrics.json"

    def raw_file(self, table: str) -> Path:
        """Return the path of one raw table, by its short name."""
        return self.raw_dir / RAW_FILENAMES[table]

    def ensure_dirs(self) -> None:
        """Create the output folders if they do not exist yet."""
        for folder in (self.clean_dir, self.out_dir, self.fig_dir):
            folder.mkdir(parents=True, exist_ok=True)

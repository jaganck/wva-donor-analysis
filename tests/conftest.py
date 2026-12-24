"""Shared fixtures: a made up sample of the six raw tables and its cleaned frames."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from wva_donors import clean
from wva_donors.config import Paths
from wva_donors.features import build_modelling_frame
from wva_donors.synthetic import SampleSpec, make_sample


@pytest.fixture(scope="session")
def sample_paths(tmp_path_factory: pytest.TempPathFactory) -> Paths:
    """Paths pointing at a freshly generated synthetic sample."""
    root = tmp_path_factory.mktemp("sample")
    make_sample(root / "raw", SampleSpec(n_donors=1200, seed=11))
    return Paths(raw_dir=root / "raw", clean_dir=root / "clean", out_dir=root / "out")


@pytest.fixture(scope="session")
def frames(sample_paths: Paths) -> dict[str, pd.DataFrame]:
    return clean.clean_all(sample_paths, write=False)


@pytest.fixture(scope="session")
def modelling(frames: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict]:
    feat, report = build_modelling_frame(frames)
    return feat, dict(report)


@pytest.fixture
def write_text(tmp_path: Path):
    """Write a small raw file with the given encoding and return its path."""

    def _write(name: str, text: str, encoding: str = "cp1252") -> Path:
        path = tmp_path / name
        path.write_text(text, encoding=encoding, newline="")
        return path

    return _write

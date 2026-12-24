"""Tests for the config and folder handling."""

from __future__ import annotations

from wva_donors import config as cfg
from wva_donors.config import Paths


def test_paths_from_root(tmp_path):
    p = Paths.from_root(tmp_path)
    assert p.raw_dir == tmp_path / "data" / "raw"
    assert p.fig_dir == tmp_path / "outputs" / "figures"
    assert p.metrics_file == tmp_path / "outputs" / "metrics.json"
    assert p.raw_file("demographics").name == "Supporter_Demographics.txt"


def test_ensure_dirs_creates_output_folders(tmp_path):
    p = Paths.from_root(tmp_path)
    assert not p.fig_dir.exists()
    p.ensure_dirs()
    assert p.fig_dir.is_dir()
    assert p.clean_dir.is_dir()


def test_root_env_var(monkeypatch, tmp_path):
    monkeypatch.setenv(cfg.ROOT_ENV_VAR, str(tmp_path))
    assert cfg.project_root() == tmp_path.resolve()
    monkeypatch.delenv(cfg.ROOT_ENV_VAR)
    monkeypatch.chdir(tmp_path)
    assert cfg.project_root() == tmp_path


def test_importing_has_no_side_effects(tmp_path, monkeypatch):
    import importlib

    monkeypatch.chdir(tmp_path)
    importlib.reload(cfg)
    assert list(tmp_path.iterdir()) == []


def test_every_feature_is_known_at_the_first_gift():
    # A guard against someone adding a post gift field to the feature lists.
    banned = ("second", "gap", "y", "ongoing")
    for col in cfg.NUMERIC_FEATURES + cfg.CATEGORICAL_FEATURES:
        assert not col.lower().startswith(banned), col
    assert len(cfg.GIFT_BAND_LABELS) == len(cfg.GIFT_BAND_EDGES) + 1

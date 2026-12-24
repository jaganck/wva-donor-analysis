"""End to end tests: the whole pipeline on the made up sample."""

from __future__ import annotations

import json
import shutil

import pytest

from wva_donors import pipeline
from wva_donors.config import Paths

FIGURES = {
    "repeat_split.png",
    "repeat_by_channel.png",
    "repeat_by_gift_size.png",
    "lift_by_decile.png",
    "calibration.png",
    "shap_summary.png",
    "rfm_segments.png",
    "survival_by_channel.png",
}


@pytest.fixture
def paths(sample_paths, tmp_path):
    return Paths(
        raw_dir=sample_paths.raw_dir, clean_dir=tmp_path / "clean", out_dir=tmp_path / "out"
    )


@pytest.mark.slow
def test_full_run_writes_metrics_and_figures(paths):
    metrics = pipeline.run(paths)
    saved = json.loads(paths.metrics_file.read_text())
    assert saved == json.loads(json.dumps(metrics))
    assert set(saved) == {"donor_base", "models", "shap", "rfm", "survival"}
    assert {p.name for p in paths.fig_dir.iterdir()} == FIGURES
    assert (paths.clean_dir / "modelling_frame.csv").exists()
    json.loads(paths.metrics_file.read_text(), parse_constant=pytest.fail)  # no NaN or Infinity


@pytest.mark.slow
def test_use_clean_gives_the_same_results(paths):
    first = pipeline.run(paths)
    shutil.rmtree(paths.raw_dir.parent / "unused", ignore_errors=True)
    cached = pipeline.run(paths, use_clean=True)
    assert cached == first


def test_use_clean_falls_back_to_raw_when_no_cache(paths, monkeypatch):
    called = {}

    def fake_clean_all(p, write=True):
        called["clean_all"] = True
        raise RuntimeError("stop here")

    monkeypatch.setattr(pipeline.clean, "clean_all", fake_clean_all)
    with pytest.raises(RuntimeError, match="stop here"):
        pipeline.run(paths, use_clean=True)
    assert called


def test_cli_missing_data_exits_with_error(tmp_path, caplog):
    code = pipeline.main(["--root", str(tmp_path), "-q"])
    assert code == 1
    assert "Raw data files not found" in caplog.text


def test_sample_flag_never_touches_real_outputs(tmp_path):
    args = pipeline.build_parser().parse_args(["--sample", "--root", str(tmp_path)])
    paths = pipeline.resolve_paths(args)
    assert paths.raw_dir == tmp_path / "data" / "sample"
    assert paths.out_dir == tmp_path / "build" / "sample"
    assert "outputs" not in paths.out_dir.parts


def test_explicit_dirs_override_defaults(tmp_path):
    args = pipeline.build_parser().parse_args(
        ["--root", str(tmp_path), "--raw-dir", "r", "--out-dir", "o"]
    )
    paths = pipeline.resolve_paths(args)
    assert str(paths.raw_dir) == "r"
    assert str(paths.out_dir) == "o"
    assert paths.clean_dir == tmp_path / "data" / "clean"


@pytest.mark.slow
def test_cli_sample_run(sample_paths, tmp_path):
    shutil.copytree(sample_paths.raw_dir, tmp_path / "data" / "sample")
    assert pipeline.main(["--sample", "--root", str(tmp_path), "-q"]) == 0
    assert (tmp_path / "build" / "sample" / "metrics.json").exists()

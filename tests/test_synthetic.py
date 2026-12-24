"""Tests for the made up sample generator."""

from __future__ import annotations

import hashlib

from wva_donors import config as cfg
from wva_donors.synthetic import SampleSpec, make_sample


def _digest(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir())}


def test_writes_all_six_files(tmp_path):
    written = make_sample(tmp_path, SampleSpec(n_donors=200, seed=1))
    assert set(written) == set(cfg.RAW_FILENAMES)
    assert all(p.exists() and p.stat().st_size > 0 for p in written.values())


def test_same_seed_same_files(tmp_path):
    make_sample(tmp_path / "a", SampleSpec(n_donors=200, seed=3))
    make_sample(tmp_path / "b", SampleSpec(n_donors=200, seed=3))
    make_sample(tmp_path / "c", SampleSpec(n_donors=200, seed=4))
    assert _digest(tmp_path / "a") == _digest(tmp_path / "b")
    assert _digest(tmp_path / "a") != _digest(tmp_path / "c")


def test_reproduces_the_real_file_quirks(tmp_path):
    make_sample(tmp_path, SampleSpec(n_donors=300, seed=5))
    demo = (tmp_path / cfg.RAW_FILENAMES["demographics"]).read_bytes()
    assert demo[:2] in (b"\xff\xfe", b"\xfe\xff")  # UTF-16 byte order mark
    demo_text = demo.decode("utf-16")
    assert "Healthy, Wealthy and Wise" in demo_text
    assert "1975-11-30" in demo_text
    donations = (tmp_path / cfg.RAW_FILENAMES["donations"]).read_text(encoding="cp1252")
    assert ",Bounceback," in donations
    assert "Hunger Crisis, East Africa" in donations
    portal = (tmp_path / cfg.RAW_FILENAMES["portal"]).read_text(encoding="cp1252")
    assert "1900-01-01" in portal


def test_committed_sample_matches_the_generator(tmp_path):
    """data/sample must be exactly what the default spec writes, so it never drifts.

    Line endings are normalised before comparing, because git may rewrite CRLF
    to LF when the sample files are committed (depending on the committer's
    platform and settings). The point of this check is content drift, not which
    newline bytes git happened to store, so we compare the content line by line.
    """
    from pathlib import Path

    committed = Path(__file__).resolve().parents[1] / "data" / "sample"
    make_sample(tmp_path)
    for name in cfg.RAW_FILENAMES.values():
        want = (committed / name).read_bytes().replace(b"\r\n", b"\n")
        got = (tmp_path / name).read_bytes().replace(b"\r\n", b"\n")
        assert want == got, name


def test_cli(tmp_path, capsys):
    from wva_donors.synthetic import main

    assert main(["--out", str(tmp_path), "--donors", "50", "--seed", "2"]) == 0
    assert "donations" in capsys.readouterr().out
    assert len(list(tmp_path.glob("*.txt"))) == 6

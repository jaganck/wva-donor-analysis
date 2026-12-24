"""Run the whole pipeline, start to finish.

The pipeline:

1. cleans the six raw tables
2. joins them and builds the donor level modelling frame
3. draws the exploratory charts
4. trains logistic, XGBoost and LightGBM, calibrates, and builds the lift table
5. explains the model with SHAP
6. segments the donor base with RFM
7. runs the Kaplan-Meier survival analysis, then writes ``metrics.json``

Usage::

    wva-pipeline                 # full run from data/raw (the real extracts)
    wva-pipeline --use-clean     # skip cleaning, reuse the cached csvs
    wva-pipeline --sample        # run on the made up sample in data/sample

``--sample`` writes everything under ``build/sample`` so it can never
overwrite the real results in ``outputs/``.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from wva_donors import clean, eda, explain, model, rfm, survival
from wva_donors.config import Paths, project_root
from wva_donors.features import build_modelling_frame

log = logging.getLogger("wva_donors")

SAMPLE_RAW_DIR = Path("data") / "sample"
SAMPLE_BUILD_DIR = Path("build") / "sample"


def run(paths: Paths, use_clean: bool = False) -> dict[str, Any]:
    """Run every stage and write ``metrics.json``.

    Args:
        paths: Input and output folders.
        use_clean: Reuse cleaned csvs from an earlier run when they exist.

    Returns:
        The metrics written to ``metrics.json``.
    """
    started = time.perf_counter()
    paths.ensure_dirs()

    if use_clean and clean.has_cleaned(paths):
        log.info("[1/5] Loading cached cleaned tables from %s", paths.clean_dir)
        frames = clean.load_cleaned(paths)
    else:
        log.info("[1/5] Cleaning raw tables from %s", paths.raw_dir)
        frames = clean.clean_all(paths, write=True)

    log.info("[2/5] Building modelling frame")
    feat, report = build_modelling_frame(frames)
    feat.to_csv(paths.clean_dir / "modelling_frame.csv", index=False)
    for key, value in report.items():
        log.info("      %-32s %s", key, value)

    log.info("[3/5] Drawing EDA charts")
    eda.run(feat, paths.fig_dir)

    log.info("[4/5] Training models")
    trained = model.train(feat, fig_dir=paths.fig_dir)
    res = trained.metrics
    log.info("      logistic kappa  %s", res["logistic"]["kappa"])
    log.info(
        "      xgboost  kappa  %s  recall %s  auc %s",
        res["xgboost"]["kappa"],
        res["xgboost"]["recall"],
        res["xgboost"]["auc"],
    )
    log.info(
        "      top decile rate %s  (baseline %s)",
        res["lift_top_decile"],
        res["baseline_repeat_rate"],
    )

    log.info("[5/7] Explaining the model with SHAP")
    shap_out = explain.run(trained.model, trained.X_test, fig_dir=paths.fig_dir)
    log.info("      top driver: %s", shap_out["top_features"][0]["feature"])

    log.info("[6/7] Segmenting the donor base with RFM")
    rfm_out = rfm.run(frames["donations"], fig_dir=paths.fig_dir)

    log.info("[7/7] Running survival analysis")
    surv = survival.run(feat, fig_dir=paths.fig_dir)
    log.info("      median days to 2nd gift by channel: %s", surv["median_days_by_channel"])

    metrics = {
        "donor_base": dict(report),
        "models": res,
        "shap": shap_out,
        "rfm": rfm_out,
        "survival": surv,
    }
    paths.metrics_file.write_text(json.dumps(metrics, indent=2) + "\n")

    log.info(
        "Done in %.0fs. Metrics -> %s, figures -> %s",
        time.perf_counter() - started,
        paths.metrics_file,
        paths.fig_dir,
    )
    return metrics


def build_parser() -> argparse.ArgumentParser:
    """Command line options for ``wva-pipeline``."""
    ap = argparse.ArgumentParser(
        prog="wva-pipeline",
        description="World Vision Australia one off donor analysis pipeline.",
    )
    ap.add_argument(
        "--use-clean",
        action="store_true",
        help="reuse cached cleaned csvs instead of re cleaning the raw files",
    )
    ap.add_argument(
        "--sample",
        action="store_true",
        help="run on the made up sample in data/sample, writing to build/sample",
    )
    ap.add_argument("--root", type=Path, default=None, help="project root (default: cwd)")
    ap.add_argument("--raw-dir", type=Path, default=None, help="folder with the six raw files")
    ap.add_argument("--clean-dir", type=Path, default=None, help="folder for cleaned csvs")
    ap.add_argument("--out-dir", type=Path, default=None, help="folder for metrics and figures")
    ap.add_argument("-q", "--quiet", action="store_true", help="only print warnings")
    return ap


def resolve_paths(args: argparse.Namespace) -> Paths:
    """Turn parsed command line options into a :class:`Paths`."""
    root = Path(args.root) if args.root else project_root()
    if args.sample:
        build = root / SAMPLE_BUILD_DIR
        base = Paths(raw_dir=root / SAMPLE_RAW_DIR, clean_dir=build / "clean", out_dir=build)
    else:
        base = Paths.from_root(root)
    return Paths(
        raw_dir=args.raw_dir or base.raw_dir,
        clean_dir=args.clean_dir or base.clean_dir,
        out_dir=args.out_dir or base.out_dir,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``wva-pipeline`` command."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(message)s",
    )
    try:
        run(resolve_paths(args), use_clean=args.use_clean)
    except FileNotFoundError as exc:
        log.error("%s", exc)
        return 1
    return 0

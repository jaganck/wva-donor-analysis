"""Redraw the README lift chart from a committed ``metrics.json``.

The real donor data never leaves World Vision, but ``outputs/metrics.json``
holds the aggregate lift table from the real run. This lets the lift chart be
rebuilt from those committed numbers without the raw data::

    python -m wva_donors.report --metrics outputs/metrics.json
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from wva_donors.model import plot_lift


def lift_chart_from_metrics(metrics_file: Path, out_file: Path) -> Path:
    """Read the lift table from ``metrics_file`` and save the chart to ``out_file``."""
    metrics = json.loads(Path(metrics_file).read_text())
    models = metrics["models"]
    return plot_lift(models["lift_table"], models["baseline_repeat_rate"], Path(out_file))


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--metrics", type=Path, default=Path("outputs/metrics.json"))
    ap.add_argument("--out", type=Path, default=None, help="default: <metrics dir>/figures")
    args = ap.parse_args(argv)
    out = args.out or args.metrics.parent / "figures" / "lift_by_decile.png"
    print(lift_chart_from_metrics(args.metrics, out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Command-line entry point to recompute and save the selected figures."""

import argparse
import os
from pathlib import Path

ALL_PLOTS = (
    "material",
    "source",
    "evolution",
    "traces",
    "certificates",
    "projectors",
    "seeds",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plot", choices=("all", *ALL_PLOTS))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("figures"),
        help="Output directory for PDF figures (default: figures)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of worker processes for ensemble runs (default: 4)",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    threads = max(1, (os.cpu_count() or 1) // args.workers)
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = str(threads)

    from .figures import render

    requested = set(ALL_PLOTS) if args.plot == "all" else {args.plot}
    render(requested, args.output, args.workers)


if __name__ == "__main__":
    main()

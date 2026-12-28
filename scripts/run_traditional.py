"""Run zero-training traditional baselines (EW, GMV, HRP, CVaR) under author 1,237-day protocol."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pools", nargs="+", type=int, choices=(30, 40, 50), default=[30, 40, 50])
    parser.add_argument("--out-root", type=Path, default=Path("results/final_exp/traditional"))
    parser.add_argument("--run-id", default="trad_author_1237")
    args = parser.parse_args()

    cmd = [
        sys.executable, "-u", "-m", "utils.traditional_eval",
        "--pools", *[str(p) for p in args.pools],
        "--output-root", str(args.out_root),
        "--run-id", args.run_id,
    ]
    subprocess.run(cmd, cwd=str(ROOT), check=True)


if __name__ == "__main__":
    main()

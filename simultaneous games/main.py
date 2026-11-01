from __future__ import annotations

import argparse
import subprocess
import sys

from experiments.run_all import run_all


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["quick", "full", "tests"], default="quick")
    parser.add_argument("--reuse-ranker", action="store_true")
    args = parser.parse_args()
    if args.mode == "tests":
        sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q"]))
    run_all(args.mode, retrain=not args.reuse_ranker)


if __name__ == "__main__":
    main()

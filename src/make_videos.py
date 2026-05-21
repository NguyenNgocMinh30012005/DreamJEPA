from __future__ import annotations

import argparse
import subprocess
import sys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["jepa_rerank"], default="jepa_rerank")
    args = parser.parse_args()
    if args.method == "jepa_rerank":
        subprocess.check_call([sys.executable, "src/eval_rerank.py", "--make-gif", "--episodes", "5"])


if __name__ == "__main__":
    main()


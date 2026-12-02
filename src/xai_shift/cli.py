from __future__ import annotations

import argparse
import json
import logging

from .analysis import analyze
from .experiment import run_experiment
from .utils import load_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/smoke.yaml")
    parser.add_argument("--analyze-only", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    config = load_config(args.config)
    output_dir = config["output_dir"]
    if not args.analyze_only:
        output_dir = run_experiment(config)
    summary = analyze(output_dir, int(config.get("bootstrap_resamples", 2000)))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()


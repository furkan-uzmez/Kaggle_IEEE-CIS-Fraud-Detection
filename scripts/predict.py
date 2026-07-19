#!/usr/bin/env python3
"""Score competition test with a trained run artifact; write outputs/submission.csv.

Example:
  uv run python scripts/train.py --config configs/final.yaml
  uv run python scripts/predict.py --config configs/final.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ieee_fraud.models.predict_run import run_predict
from ieee_fraud.models.train_run import load_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Predict on IEEE-CIS competition test and write submission.csv."
    )
    parser.add_argument(
        "--config",
        required=True,
        type=Path,
        help="Path to experiment YAML (repo-relative or absolute), e.g. configs/final.yaml",
    )
    parser.add_argument(
        "--submission",
        type=Path,
        default=None,
        help="Override submission CSV path (default: outputs/submission.csv)",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Override run directory containing model.joblib",
    )
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
        if args.submission is not None:
            config["submission_path"] = str(args.submission)
        if args.run_dir is not None:
            config["run_dir"] = str(args.run_dir)
        result = run_predict(config)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except (ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(
        f"run_id={result.get('run_id')} "
        f"model={result.get('model')} "
        f"n_test={result.get('n_test')} "
        f"n_features={result.get('n_features')} "
        f"score_mean={result.get('score_mean')} "
        f"submission={result.get('submission_path')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

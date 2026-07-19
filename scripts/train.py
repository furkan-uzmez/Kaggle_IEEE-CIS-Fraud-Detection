#!/usr/bin/env python3
"""Run a single baseline experiment from a YAML config.

Example:
  uv run python scripts/train.py --config configs/experiments/001_prior_baseline.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ieee_fraud.models.train_run import load_config, run_experiment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train one IEEE-CIS baseline experiment.")
    parser.add_argument(
        "--config",
        required=True,
        type=Path,
        help="Path to experiment YAML (repo-relative or absolute)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override config seed (for multi-seed finalist evaluation)",
    )
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
        if args.seed is not None:
            config["seed"] = int(args.seed)
        result = run_experiment(config)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    metrics = result.get("metrics") or {}
    print(
        f"run_id={result.get('run_id')} "
        f"model={result.get('model')} "
        f"roc_auc={metrics.get('roc_auc')} "
        f"pr_auc={metrics.get('pr_auc')} "
        f"run_dir={result.get('run_dir')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

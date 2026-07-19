#!/usr/bin/env python3
"""Run LightGBM HPO (random search) + multi-seed finalist evaluation.

Example:
  uv run python scripts/tune.py --config configs/tuning/lightgbm.yaml
  uv run python scripts/tune.py --config configs/tuning/lightgbm.yaml --smoke --n-trials 5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ieee_fraud.models.hpo import load_tuning_config, run_hpo_study


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="IEEE-CIS LightGBM HPO (random search on time-ordered val)."
    )
    parser.add_argument(
        "--config",
        required=True,
        type=Path,
        help="Path to tuning YAML (repo-relative or absolute)",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=None,
        help="Override n_trials from config",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override study seed from config",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Enable smoke mode (subsample train/val for a quick study)",
    )
    parser.add_argument(
        "--study-name",
        type=str,
        default=None,
        help="Override study_name (output folder under outputs/hpo/)",
    )
    args = parser.parse_args(argv)

    try:
        config = load_tuning_config(args.config)
        if args.n_trials is not None:
            config["n_trials"] = int(args.n_trials)
        if args.seed is not None:
            config["seed"] = int(args.seed)
        if args.smoke:
            config["smoke"] = True
        if args.study_name is not None:
            config["study_name"] = args.study_name

        result = run_hpo_study(config)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    ms = result.get("multi_seed") or {}
    print(
        f"study={result.get('study_name')} "
        f"n_trials={result.get('n_trials')} "
        f"best_roc_auc={result.get('best_roc_auc')} "
        f"best_pr_auc={result.get('best_pr_auc')} "
        f"multi_seed_roc={ms.get('roc_auc_mean')}+/-{ms.get('roc_auc_std')} "
        f"study_dir={result.get('study_dir')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

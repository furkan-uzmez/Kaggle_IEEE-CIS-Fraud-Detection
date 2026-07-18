# IEEE-CIS Fraud Detection

Leakage-safe, local tabular pipeline for the [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) competition (portfolio / research use).

## Problem

- **Target:** `isFraud` (binary)
- **Primary metric:** ROC-AUC (selection and reporting)
- **Always log:** PR-AUC (class imbalance context)
- **Do not use:** Accuracy for model selection
- Competition test has **no labels** — claims use CV / OOF / holdout only

## Data placement

Place competition files under `data/raw/` (not committed):

```text
data/raw/
  train_transaction.csv
  train_identity.csv
  test_transaction.csv
  test_identity.csv
  sample_submission.csv
```

## Install

Requires [uv](https://github.com/astral-sh/uv) and Python ≥ 3.11.

```bash
uv sync --extra dev
```

Optional GPU XGBoost extra:

```bash
uv sync --extra dev --extra gpu-xgb
```

## Reproduce Phase 1

After data is in `data/raw/`:

```bash
uv run python scripts/prepare_data.py
uv run python scripts/train.py --config configs/experiments/baseline_lgbm.yaml
```

Exact experiment configs and metrics are filled in as Phase 1 runs complete. Always prefer time-aware validation via `TransactionDT`.

## Structure

```text
.
├── configs/experiments/   # YAML experiment configs
├── data/
│   ├── raw/               # competition CSVs (gitignored)
│   ├── interim/           # cleaned joins
│   └── splits/            # time-aware train/valid artifacts
├── notebooks/             # decision / analysis notebooks
├── outputs/               # metrics, models, plots (gitignored)
├── scripts/               # CLI entrypoints (prepare, train, …)
├── src/ieee_fraud/        # package
└── tests/
```

## Notes

- Never use `TransactionID` as a feature.
- Time-aware splits via `TransactionDT`; do not rely on shuffle-only KFold as the sole protocol.
- Stateful preprocessing only inside train folds / sklearn `Pipeline`.
- Phase 1 GBDT models use **native NaN** (no premature imputation for LightGBM/XGBoost).
- Paths resolve from `ieee_fraud.config.PROJECT_ROOT` (repo-relative); avoid absolute machine paths in notebooks or committed outputs.
- YAGNI: no MLflow, full CI, ensemble, or heavy HPO before the Phase 1 gate.

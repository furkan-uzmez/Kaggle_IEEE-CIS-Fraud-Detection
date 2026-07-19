# IEEE-CIS Fraud Detection

Leakage-safe, reproducible tabular modeling pipeline for the [IEEE-CIS Fraud Detection competition](https://www.kaggle.com/c/ieee-fraud-detection). The repository is intended for portfolio and research use: it documents time-aware validation, fraud-focused metrics, feature-group experiments, lightweight hyperparameter search, and competition-test prediction.

## What this project does

- Joins the competition's transaction and identity tables.
- Uses `TransactionDT` for time-ordered train/validation/test splits.
- Excludes `TransactionID` from model features.
- Provides prior, logistic-regression, and LightGBM baselines.
- Tracks ROC-AUC and PR-AUC rather than accuracy for this imbalanced problem.
- Supports feature-group experiments, random-search HPO, finalist training, and submission generation.

## Requirements

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/)
- Sufficient local storage and memory for the Kaggle data and intermediate parquet files
- Kaggle access to download the IEEE-CIS competition data

The optional `gpu-xgb` dependency group is available for experiments that use GPU-enabled XGBoost. The current Phase 1–2 pipeline uses LightGBM and does not require a GPU.

## Installation

```bash
uv sync --extra dev
```

Optional GPU XGBoost dependencies:

```bash
uv sync --extra dev --extra gpu-xgb
```

No environment variables or API keys are required by the repository. Never commit `kaggle.json`, `.env` files, or other credentials.

## Quick start

Run the test suite after installation:

```bash
uv run pytest -q
```

Then download the competition files from Kaggle and place them under `data/raw/`. The expected files are:

```text
data/raw/
├── train_transaction.csv
├── train_identity.csv
├── test_transaction.csv
├── test_identity.csv
└── sample_submission.csv
```

The data is intentionally not committed. After the files are available, prepare the joined data and time-aware split manifests:

```bash
uv run python scripts/prepare_data.py
```

This writes the local intermediate dataset under `data/interim/` and split ID manifests under `data/splits/`.

## Data access and usage restrictions

The raw data comes from the [IEEE-CIS Fraud Detection Kaggle competition](https://www.kaggle.com/c/ieee-fraud-detection). Download it directly from Kaggle and follow the competition's current terms and license. Do not redistribute the raw CSV files, local extraction archive, split data containing private copies of the dataset, or generated model artifacts that embed restricted data.

The repository contains code, configuration, tests, notebooks, and aggregate experiment documentation. `data/raw/`, `data/interim/`, `data/splits/`, and `outputs/` are excluded through `.gitignore` and must remain out of public commits.

## Reproduction workflow

### Phase 1: baseline portfolio

After running `prepare_data.py`, train the three baseline configurations:

```bash
uv run python scripts/train.py --config configs/experiments/001_prior_baseline.yaml
uv run python scripts/train.py --config configs/experiments/002_logreg_base.yaml
uv run python scripts/train.py --config configs/experiments/003_lgbm_base.yaml
```

Metrics are written to `outputs/runs/<run_id>/metrics.json`. The validation protocol is a time-ordered holdout from `data/splits/` (`n_train=413378`, `n_val=88581`). The competition test set has no labels, so it is never used for model selection or metric calculation.

### Smoke pre-flight

Before a long full-data training run, set `smoke: true` in the selected experiment YAML and run it once:

```bash
uv run python scripts/train.py --config configs/experiments/003_lgbm_base.yaml
```

Smoke mode uses the configured `smoke_rows` value, currently `5000`, and exercises the pipeline and artifact-writing paths on a smaller time-sorted sample. Set `smoke: false` before producing the full-data result.

### Phase 2: feature groups, HPO, and prediction

Run the identity feature-group experiment:

```bash
uv run python scripts/train.py --config configs/experiments/004_lgbm_identity.yaml
```

Run a quick HPO smoke study:

```bash
uv run python scripts/tune.py \
  --config configs/tuning/lightgbm.yaml \
  --smoke \
  --n-trials 5 \
  --study-name lgbm_phase2_hpo_smoke
```

For a serious leaderboard submission, re-tune on the full data before locking `configs/final.yaml`:

```bash
uv run python scripts/tune.py --config configs/tuning/lightgbm.yaml
uv run python scripts/train.py --config configs/final.yaml
uv run python scripts/predict.py --config configs/final.yaml
```

The final training command writes `outputs/runs/final_lgbm/model.joblib` and metrics. The prediction command writes `outputs/submission.csv`; it does not calculate test metrics because the competition test set is unlabeled.

## Current validation results

The values below are local holdout results, not Kaggle leaderboard scores. They were produced with `smoke: false`.

### Phase 1 baselines

| Run | Model | ROC-AUC | PR-AUC |
| --- | --- | ---: | ---: |
| `001_prior_baseline` | Prior | 0.500000 | 0.034341 |
| `002_logreg_base` | Logistic regression | 0.844758 | 0.425078 |
| `003_lgbm_base` | LightGBM | 0.917827 | 0.577974 |

### Phase 2 finalist

| Run | Model | ROC-AUC | PR-AUC | Features |
| --- | --- | ---: | ---: | ---: |
| `final_lgbm` | LightGBM | 0.923366 | 0.603556 | 433 |

The Phase 2 finalist parameters were selected by a smoke HPO study with five trials on an early time slice. The reported full-data holdout metrics are real, but the parameters should be re-tuned on full data before treating the result as a serious leaderboard submission.

## Modeling contract

| Item | Decision |
| --- | --- |
| Unit of observation | One transaction (`TransactionID`) |
| Target | `isFraud` in `{0, 1}` |
| Primary metric | ROC-AUC |
| Secondary metric | PR-AUC, always logged for class-imbalance context |
| Forbidden selection metric | Accuracy |
| Split | Time-ordered by `TransactionDT` |
| Feature exclusion | `TransactionID` is never a model feature |
| GBDT missing values | Native NaN; no premature global imputation |
| Stateful preprocessing | Inside training folds or an sklearn `Pipeline` |

The contract and its rationale are also recorded in `notebooks/01_data_understanding.ipynb`.

## Feature groups

| Group | Role |
| --- | --- |
| `base` | Transaction-side columns, excluding ID, target, and identity columns |
| `identity` | `id_*`, `Device*`, and `has_identity` when available |
| `history` | Empty stub reserved for future time-safe aggregations |

Feature groups are configured in the experiment, tuning, and final YAML files. If no groups are specified, training preserves the Phase 1 behavior of using all non-excluded columns.

## Repository layout

```text
.
├── configs/
│   ├── experiments/       # Baseline and feature-group YAML configurations
│   ├── final.yaml         # Locked finalist configuration
│   └── tuning/            # LightGBM search space
├── data/
│   ├── raw/               # Local Kaggle files; not committed
│   ├── interim/           # Local joined/cleaned parquet; not committed
│   └── splits/            # Local time-aware ID manifests; not committed
├── notebooks/             # Data understanding and model analysis
├── outputs/               # Local metrics, models, HPO results, and submissions
├── scripts/               # Data preparation, training, tuning, and prediction CLIs
├── src/ieee_fraud/        # Reusable package code
├── tests/                 # Regression and pipeline tests
├── pyproject.toml         # Project metadata and dependencies
└── uv.lock                # Reproducible dependency lockfile
```

## Development

Install the development dependencies and run the checks:

```bash
uv sync --extra dev
uv run pytest -q
uv run ruff check .
```

The package uses a `src/` layout and tests import it through the project configuration. Keep data-dependent outputs local and do not commit generated files, credentials, or private absolute paths.

## Security and public-release notes

- Never commit Kaggle credentials, `.env` files, raw competition data, model files, or local experiment outputs.
- Run secret scanning on the full Git history before publishing, not only on the current working tree.
- Review executed notebook outputs for local paths, user identifiers, and data samples before release.
- Report security issues privately to the repository owner rather than opening a public issue with sensitive details.

## License and citation

This repository does not currently include a `LICENSE` or `CITATION.cff` file. Add an explicit code license before presenting the repository as open source. The IEEE-CIS dataset remains subject to Kaggle's competition terms and is not licensed by this repository.

If you use this project, cite the repository and the [IEEE-CIS Fraud Detection competition](https://www.kaggle.com/c/ieee-fraud-detection).

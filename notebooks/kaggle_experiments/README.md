
# Kaggle experiment notebooks (waves 1–5)

Self-contained notebooks (no `src/` imports). Each ends by writing **`submission.csv`**.

| Notebook | Wave |
| --- | --- |
| `01_wave_full_hpo_multiseed.ipynb` | Full HPO (Optuna+SQLite resume) + multi-seed → submission |
| `02_wave_const_spw_groups.ipynb` | Constant drop / SPW / base vs identity |
| `03_wave_log1p_time_fe.ipynb` | log1p Amt + DT time FE |
| `04_wave_history_ablation.ipynb` | Time-safe card1 history |
| `05_wave_catboost_ensemble.ipynb` | LGBM + CatBoost blend |

## Kaggle

1. Create a Notebook on competition **IEEE-CIS Fraud Detection** (or add the competition dataset).
2. Upload one of these notebooks (or copy cells).
3. **GPU optional** (LightGBM CPU is fine; CatBoost too).
4. Set `CFG.smoke = True` first for a pipeline check; then `False` for full runs.
5. **Run All** → output `submission.csv` under `/kaggle/working`.
6. Submit that file.

## Local

```bash
# data under data/raw or data/ieee-fraud-detection
cd notebooks/kaggle_experiments
# open in Jupyter and Run All, or:
# uv run jupyter nbconvert --execute --to notebook --inplace 01_wave_full_hpo_multiseed.ipynb
```

Outputs go to `outputs/kaggle_experiments/` locally.

## Wave 1 HPO resume (SQLite, stdlib only)

Wave 1 stores each finished trial in **SQLite** (no Optuna dependency):

- DB: `/kaggle/working/optuna_wave1.db` (local: `outputs/kaggle_experiments/optuna_wave1.db`)
- Table `trials`, keyed by `(study_name, trial_id)`
- Mirror CSV: `wave1_hpo_trials.csv` after every trial

**If the kernel dies mid-HPO:** re-run the notebook. Trials already `COMPLETE` in the DB are **skipped**; unfinished `trial_id`s continue until `CFG.n_trials`.

**Optional:** `CFG.hpo_timeout_sec = 8 * 3600` to exit before Kaggle kills the session; re-run later to resume.

**Across sessions:** download the `.db` from Output; next run keep it in `/kaggle/working` or point `WORK_DIR` at a folder that still has the file.

## Notes

- Primary metric **ROC-AUC**; always log **PR-AUC**.
- Time-ordered split; never use `TransactionID` as a feature.
- Waves are **separate experiments** — run in order if you want to chain params via summary JSON in `WORK_DIR`.
- Full IEEE train is large; expect long runtime and high RAM on full `smoke=False`.

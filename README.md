# HRSS anomaly detection

Detecting anomalies in sensor data from a high-rack storage system (HRSS), using the
`HRSS_anomalous_optimized.csv` dataset (19,634 rows, 18 sensor columns + timestamp + label).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YNagarajukalimera/hrss-anomaly-detection/blob/main/notebooks/01_eda.ipynb)


## Dataset
- File: `data/raw/HRSS_anomalous_optimized.csv` (1.6 MB, committed so the project runs offline).
- Source: https://www.kaggle.com/code/anshumoudgil/iiot-or-industry-4-0-storage-system-stats-tree/input
- Target `Labels`: 0 = normal, 1 = anomaly (23% anomalies).

## Key findings
1. `Timestamp` resets 110 times, so the file is **111 separate runs** concatenated. All splitting, rolling features and CV respect run boundaries.
2. A random row split is badly leaky: ROC-AUC 0.98 vs **0.76** when whole runs are held out. All evaluation here holds out whole runs.
3. Results (tuned XGBoost, 117 features):

| Evaluation | PR-AUC | ROC-AUC | F1 | Anomaly rate |
|---|---|---|---|---|
| Run-grouped 5-fold CV over all 111 runs (out-of-fold) | 0.59 | 0.76 | 0.51 | 0.23 |
| Chronological hold-out, final 16 runs | 0.24 | 0.56 | 0.20 | 0.16 |

4. The big gap between the two rows is **drift**: the anomaly rate jumps to ~50% in the middle of the file, and per-run performance is bimodal (4 of 16 test runs detected very well, 6 of 16 with ROC-AUC < 0.5).

## Limitations (worth discussing in the report)
- The chronological test set is only 16 runs, so its metrics are noisy.
- Engineered rolling features did not clearly beat raw sensors in CV (differences are within fold-to-fold noise).
- Short anomaly bursts (<= 100 rows) are mostly missed in the test period.
- The model partly learns "later in a run = more suspicious" (`time_in_run`), causing late-run false alarms.
- The deployed threshold (0.395) comes from out-of-fold predictions over all runs; thresholds that suit one run do not suit another.

## Repository layout
```
data/raw/           original CSV            data/processed/  generated splits + demo runs
src/                config, data_prep, features, train, evaluate, predict, download_data
notebooks/          01_eda -> 02_features_and_split -> 03_modelling -> 04_evaluation -> 05_demo
app/app.py          Gradio demo             models/          saved model bundle
reports/figures/    plots for the report    reports/tables/  metric tables (CSV)
```

## How to run
**Colab:** open `notebooks/01_eda.ipynb` via the badge. The first cell clones the repo and installs
`requirements.txt`. Run notebooks **in order 01 -> 05** (03 writes the tuned model that 04 loads; 04 writes the deployed model that 05 loads).
Total runtime is about 5 minutes on a free CPU runtime.

**Local:**
```bash
pip install -r requirements.txt
cd notebooks && jupyter nbconvert --to notebook --execute --inplace 0*.ipynb
python app/app.py          # Gradio demo; upload data/processed/demo_run_best.csv
```
Everything uses `SEED = 42` (see `src/config.py`).

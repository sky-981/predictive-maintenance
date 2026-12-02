# Predictive Maintenance System

Predictive maintenance project using NASA's simulated turbofan data. LightGBM estimates how many cycles an engine has left. A separate Isolation Forest scores unusual sensor readings. Both run locally; there's no live app yet.

## Why this project

An estimate of 20 cycles is useful only if a maintenance team knows what to do with it. A late warning can mean a breakdown, but too many early warnings get ignored. The idea is to build up to a simple workflow: flag a reading, let an operator inspect it, and record whether the warning was useful.

## Results

On the official **FD001 test set**, the tuned LightGBM model reduced RMSE from **20.10 to 19.05 cycles** (5.2%). Both models were frozen before the comparison, and each of the 100 test engines contributed one prediction at its last observed cycle.

| Metric (lower is better) | Raw LightGBM baseline | Tuned LightGBM |
|---|---:|---:|
| RMSE (cycles) | 20.10 | **19.05** |
| MAE (cycles) | 15.19 | **14.25** |
| C-MAPSS penalty | 765.44 | **736.96** |

The number I wouldn't skip: engine 41 had **18 cycles** left and the model predicted **71.06**. That's why the table includes the C-MAPSS score, which penalizes giving an engine too much time more than giving it too little. These results are for FD001 only.

## How it works

```mermaid
flowchart LR
    Data["FD001 sensor readings"] --> Split["Split by engine"]
    Split --> RUL["LightGBM: cycles left"]
    Split --> Anomaly["Isolation Forest: unusual readings"]
    RUL --> MLflow["MLflow: runs and models"]
```

- **Split by engine, not by row.** Cycles 50 and 51 from the same engine are likely to look alike. Putting one in training and the other in validation would make the model look better than it is on a new engine. The split is 80 training engines and 20 different validation engines.
- **More features didn't clearly help.** The first baseline predicts the training average. The next two use LightGBM: one gets the current cycle and readings; the other also gets rolling averages, lags and slopes. The raw inputs won the tuning search across grouped folds within the 80 training engines, so that's what the tuned model uses.
- **Anomaly score is a separate signal.** The forest fits on the first 30 cycles of the training engines. On all 20 held-out engines, the median score was higher near failure than early on. That was a sanity check, not a calibrated alert or probability of failure.

## Run locally

Git and Python 3.11 are enough for this PowerShell setup. No Docker, GPU or API key needed.

```powershell
git clone https://github.com/sky-981/predictive-maintenance-system.git
cd predictive-maintenance-system
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q
```

From the [NASA PCoE dataset repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/), download **6. Turbofan Engine Degradation Simulation**. Extract `train_FD001.txt`, `test_FD001.txt`, and `RUL_FD001.txt` directly into `data/raw/cmapss/`. The training commands only need `train_FD001.txt`; the other two files are for the frozen test comparison. Data and trained models are not bundled with the repository.

### Train and track experiments

Use SQLite directly to log MLflow runs without a background service:

```powershell
$env:MLFLOW_TRACKING_URI = 'sqlite:///./mlflow.db'
.\.venv\Scripts\python.exe -m predictive_maintenance.models.train_rul --baselines
.\.venv\Scripts\python.exe -m predictive_maintenance.models.tune_rul
```

Keep the printed run IDs for `raw-lightgbm` and `frozen-tuned`. To reproduce the final comparison, set `$baselineRun` and `$tunedRun` to those IDs and run:

```powershell
.\.venv\Scripts\python.exe -m predictive_maintenance.models.tune_rul --compare-test $baselineRun $tunedRun
```

Run that comparison after choosing a configuration, not as part of tuning. MLflow records model parameters, metrics and artifacts locally.

To inspect the runs in a browser, start MLflow from the repository root and open `http://127.0.0.1:5000`. Stop it with Ctrl+C when finished:

```powershell
$artifactRoot = ([uri]::new((Join-Path (Get-Location) 'mlartifacts'))).AbsoluteUri
.\.venv\Scripts\python.exe -m mlflow server --backend-store-uri sqlite:///./mlflow.db --default-artifact-root $artifactRoot --host 127.0.0.1 --port 5000 --workers 1
```

## Where to start in the code

- [Exploratory notebook](notebooks/00_eda.ipynb): sensor trends and engine lifetimes.
- [Data split](src/predictive_maintenance/data/split.py) and [feature pipeline](src/predictive_maintenance/features/pipeline.py): how readings become model inputs.
- [Tuning](src/predictive_maintenance/models/tune_rul.py) and [error analysis](src/predictive_maintenance/evaluation/error_analysis.py): how models are compared and where they miss.
- [Anomaly detector](src/predictive_maintenance/models/anomaly.py): the separate early-life reference model.

## What's next

- Add SHAP explanations and a separate model for "will it fail within the next N cycles?" Pick an alert threshold by looking at missed failures and false alarms.
- Serve predictions through FastAPI, including recent history when a feature needs it. Store readings, model versions, alerts and operator feedback in an application database separate from MLflow's SQLite database.
- Add a small Streamlit dashboard and Evidently drift checks. Drift should prompt a review, not automatically replace the model.

The demo will use simulated readings and operator feedback. A RUL estimate isn't a guaranteed failure date, and an explanation of the prediction isn't a diagnosis of a physical part.


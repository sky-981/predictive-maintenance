import argparse
import os
from pathlib import Path

import mlflow
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.model_selection import GroupKFold

from predictive_maintenance.data.load import (
    CMAPSS_COLUMNS,
    load_rul_truth,
    load_test_data,
    load_train_data,
)
from predictive_maintenance.data.split import apply_unit_split, assert_no_unit_overlap, split_units
from predictive_maintenance.evaluation.metrics import cmapss_score, mae, rmse
from predictive_maintenance.features.engineer import FeatureConfig, transform_features

FEATURE_SETS = {
    "raw": None,
    "history5": FeatureConfig(),
    "history10": FeatureConfig(rolling_windows=(10,), lags=(1, 10), slope_window=10),
}
GRID = [(15, 0.05, 200), (31, 0.05, 200), (15, 0.1, 100), (31, 0.03, 300)]
EXPERIMENT = "fd001-rul-tuning"


def model_inputs(rows: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    raw = rows.loc[:, CMAPSS_COLUMNS].sort_values(["unit_id", "cycle"]).reset_index(drop=True)
    config = FEATURE_SETS[feature_set]
    return (raw if config is None else transform_features(raw, config)).drop(columns="unit_id")


def last_cycle_inputs(rows: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    ordered = rows.sort_values(["unit_id", "cycle"]).reset_index(drop=True)
    # build history before taking one prediction per engine
    return model_inputs(ordered, feature_set).loc[~ordered["unit_id"].duplicated(keep="last")]


def tune(data_dir: Path) -> str:
    data = load_train_data(data_dir).sort_values(["unit_id", "cycle"])
    split = split_units(data)
    assert_no_unit_overlap(split)
    train, val = apply_unit_split(data, split)
    folds = list(GroupKFold(n_splits=3).split(train, groups=train["unit_id"]))
    best = (float("inf"), "", 0, 0.0, 0)
    mlflow.set_experiment(EXPERIMENT)
    for feature_set in FEATURE_SETS:
        inputs = model_inputs(train, feature_set)
        for leaves, rate, trees in GRID:
            with mlflow.start_run(run_name=f"{feature_set}-{leaves}-{rate}-{trees}"):
                model = LGBMRegressor(
                    num_leaves=leaves, learning_rate=rate, n_estimators=trees,
                    n_jobs=2, random_state=0, verbosity=-1,
                )
                errors = []
                for fit, check in folds:
                    model.fit(inputs.iloc[fit], train["rul"].iloc[fit])
                    errors.append(rmse(train["rul"].iloc[check], model.predict(inputs.iloc[check])))
                score = sum(errors) / len(errors)
                mlflow.log_params({"features": feature_set, **model.get_params()})
                mlflow.log_metric("cv_mean_rmse", score)
                for i, error in enumerate(errors):
                    mlflow.log_metric("cv_fold_rmse", error, step=i)
                best = min(best, (score, feature_set, leaves, rate, trees))

    score, feature_set, leaves, rate, trees = best
    model = LGBMRegressor(
        num_leaves=leaves, learning_rate=rate, n_estimators=trees,
        n_jobs=2, random_state=0, verbosity=-1,
    )
    inputs = model_inputs(train, feature_set)
    model.fit(inputs, train["rul"])
    pred = model.predict(model_inputs(val, feature_set))
    with mlflow.start_run(run_name="frozen-tuned") as run:
        metrics = {
            "cv_mean_rmse": score, "val_rmse": rmse(val["rul"], pred),
            "val_mae": mae(val["rul"], pred), "val_cmapss_sum": cmapss_score(val["rul"], pred),
        }
        mlflow.log_params({"features": feature_set, **model.get_params()})
        mlflow.log_metrics(metrics)
        mlflow.lightgbm.log_model(model, artifact_path="model", input_example=inputs.iloc[:8])
        print(run.info.run_id, feature_set, leaves, rate, trees, metrics)
        return run.info.run_id


def compare_test(data_dir: Path, baseline_id: str, tuned_id: str) -> None:
    client = mlflow.MlflowClient()
    baseline, tuned = [client.get_run(run_id) for run_id in (baseline_id, tuned_id)]
    if (baseline.info.run_name, tuned.info.run_name) != ("raw-lightgbm", "frozen-tuned"):
        raise ValueError("expected Phase 2 raw baseline and frozen tuned run")
    if any("test_rmse" in run.data.metrics for run in (baseline, tuned)):
        raise ValueError("official test metrics are already recorded")
    readings = load_test_data(data_dir)
    units = readings["unit_id"].drop_duplicates().sort_values()
    truth = load_rul_truth(data_dir).set_index("unit_id").loc[units, "rul_truth"]
    results = []
    for run, feature_set in ((baseline, "raw"), (tuned, tuned.data.params["features"])):
        model = mlflow.pyfunc.load_model(f"runs:/{run.info.run_id}/model")
        pred = model.predict(last_cycle_inputs(readings, feature_set))
        results.append((run.info.run_id, {
            "test_rmse": rmse(truth, pred), "test_mae": mae(truth, pred),
            "test_cmapss_sum": cmapss_score(truth, pred), "test_engines": float(len(truth)),
        }))
    for run_id, metrics in results:
        for key, value in metrics.items():
            client.log_metric(run_id, key, value)
        print(run_id, metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare-test", nargs=2, metavar=("BASELINE_RUN", "TUNED_RUN"))
    args = parser.parse_args()
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    data_dir = Path("data/raw/cmapss")
    if args.compare_test:
        compare_test(data_dir, *args.compare_test)
    else:
        tune(data_dir)

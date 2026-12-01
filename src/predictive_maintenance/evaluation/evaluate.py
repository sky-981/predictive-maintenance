import argparse
import math
import os
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

from predictive_maintenance.data.load import load_train_data
from predictive_maintenance.data.split import apply_unit_split, assert_no_unit_overlap, split_units
from predictive_maintenance.evaluation.metrics import cmapss_score, mae, rmse
from predictive_maintenance.features.pipeline import FeaturePipeline
from predictive_maintenance.models.train_rul import baseline_inputs


def evaluate(data_dir: Path, run_ids: list[str]) -> None:
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    client = MlflowClient()
    experiment = client.get_experiment_by_name("fd001-rul-baselines")
    runs = [client.get_run(run_id) for run_id in run_ids]
    expected = {"mean", "raw-lightgbm", "engineered-lightgbm"}
    if len(runs) != 3 or {run.info.run_name for run in runs} != expected:
        raise ValueError("supply one saved run from each baseline")
    if not experiment or any(run.info.experiment_id != experiment.experiment_id for run in runs):
        raise ValueError("runs must belong to the FD001 baseline experiment")

    data = load_train_data(data_dir, subset="FD001")
    split = split_units(data, random_state=0)
    assert_no_unit_overlap(split)
    train, validation = apply_unit_split(data, split)
    raw, engineered, target = baseline_inputs(validation, FeaturePipeline().fit(train))
    for run in runs:
        run_id = run.info.run_id
        inputs = engineered if run.info.run_name == "engineered-lightgbm" else raw
        model = mlflow.pyfunc.load_model(f"runs:/{run_id}/model")
        pred = model.predict(inputs)
        metrics = {
            "val_rmse": rmse(target, pred),
            "val_mae": mae(target, pred),
            "val_cmapss_sum": cmapss_score(target, pred),
            "val_late_rate_rul_le_20": float((pred[target <= 20] > target[target <= 20]).mean()),
        }
        if not math.isclose(metrics["val_rmse"], run.data.metrics["val_rmse"], rel_tol=1e-8):
            raise ValueError("validation RMSE differs from the training run")
        for key, value in metrics.items():
            client.log_metric(run_id, key, value)
        print(run.info.run_name, run_id, metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_ids", nargs=3)
    evaluate(Path("data/raw/cmapss"), parser.parse_args().run_ids)

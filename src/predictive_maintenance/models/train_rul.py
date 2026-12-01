import argparse
import os
from pathlib import Path

import mlflow
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_squared_error

from predictive_maintenance.data.load import CMAPSS_COLUMNS, DEFAULT_RUL_CLIP, load_train_data
from predictive_maintenance.data.split import apply_unit_split, assert_no_unit_overlap, split_units
from predictive_maintenance.features.pipeline import FeaturePipeline


def log_tracking_check() -> str:
    uri = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    mlflow.set_tracking_uri(uri)
    # keep smoke metrics out of the baseline model comparisons
    mlflow.set_experiment("rul-tracking-checks")
    with mlflow.start_run(run_name="tracking-check") as run:
        mlflow.log_param("test", 1)
        mlflow.log_metric("dummy", 0.5)
        return run.info.run_id


def baseline_inputs(frame: pd.DataFrame, pipeline: FeaturePipeline):
    rows = frame.sort_values(["unit_id", "cycle"]).reset_index(drop=True)
    # the pipeline sorts by engine and cycle, so targets must follow the same order
    raw = rows.loc[:, CMAPSS_COLUMNS].drop(columns="unit_id")
    engineered = pipeline.transform(rows).drop(columns="unit_id")
    return raw, engineered, rows["rul"]


def train_baselines(data_dir: Path) -> dict[str, float]:
    data = load_train_data(data_dir, subset="FD001")
    split = split_units(data, random_state=0)
    assert_no_unit_overlap(split)
    train, val = apply_unit_split(data, split)
    pipeline = FeaturePipeline().fit(train)
    raw_train, eng_train, y_train = baseline_inputs(train, pipeline)
    raw_val, eng_val, y_val = baseline_inputs(val, pipeline)

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment("fd001-rul-baselines")
    scores = {}
    for name, x_train, x_val in (
        ("mean", raw_train, raw_val),
        ("raw-lightgbm", raw_train, raw_val),
        ("engineered-lightgbm", eng_train, eng_val),
    ):
        with mlflow.start_run(run_name=name):
            model = (
                DummyRegressor(strategy="mean") if name == "mean"
                else LGBMRegressor(random_state=0, n_jobs=2, verbosity=-1)
            )
            model.fit(x_train, y_train)
            scores[name] = float(mean_squared_error(y_val, model.predict(x_val)) ** 0.5)
            mlflow.log_params(model.get_params())
            mlflow.log_params({
                "subset": "FD001", "rul_clip": DEFAULT_RUL_CLIP, "split_seed": 0,
                "train_units": len(split.train_unit_ids), "val_units": len(split.val_unit_ids),
                "train_rows": len(train), "val_rows": len(val), "features": x_train.shape[1],
            })
            mlflow.log_metric("val_rmse", scores[name])
            if name == "mean":
                mlflow.sklearn.log_model(model, artifact_path="model", input_example=x_train[:6])
            else:
                mlflow.lightgbm.log_model(model, artifact_path="model", input_example=x_train[:6])
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--baselines", action="store_true")
    if parser.parse_args().baselines:
        print(train_baselines(Path("data/raw/cmapss")))
    else:
        print(log_tracking_check())

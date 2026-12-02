import os
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

from predictive_maintenance.data.load import load_train_data
from predictive_maintenance.data.split import apply_unit_split, assert_no_unit_overlap, split_units
from predictive_maintenance.features.pipeline import FeaturePipeline

FAILURE_HORIZON = 30
BASELINE_THRESHOLD = 0.5
EXPERIMENT = "fd001-failure-classifier"


def classifier_inputs(
    rows: pd.DataFrame, pipeline: FeaturePipeline,
) -> tuple[pd.DataFrame, pd.Series]:
    ordered = rows.sort_values(["unit_id", "cycle"]).reset_index(drop=True)
    # use actual remaining cycles for labels, not the clipped regression target
    target = ordered["rul_raw"].le(FAILURE_HORIZON).astype(int)
    inputs = pipeline.transform(ordered).drop(columns="unit_id")
    return inputs, target


def train_failure_classifier(data_dir: Path) -> str:
    data = load_train_data(data_dir, subset="FD001")
    split = split_units(data)
    assert_no_unit_overlap(split)
    train, validation = apply_unit_split(data, split)
    pipeline = FeaturePipeline().fit(train)
    x_train, y_train = classifier_inputs(train, pipeline)
    x_val, y_val = classifier_inputs(validation, pipeline)

    model = LGBMClassifier(class_weight="balanced", random_state=0, n_jobs=2, verbosity=-1)
    model.fit(x_train, y_train)
    scores = np.asarray(model.predict_proba(x_val))[:, 1]
    predicted = scores >= BASELINE_THRESHOLD
    precision, recall, _ = precision_recall_curve(y_val, scores)
    metrics = {
        "val_pr_auc": float(auc(recall, precision)),
        "val_average_precision": float(average_precision_score(y_val, scores)),
        "val_recall_at_0_5": float(recall_score(y_val, predicted)),
        "val_precision_at_0_5": float(precision_score(y_val, predicted, zero_division=0)),
    }

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="fail-within-30-cycles") as run:
        mlflow.log_params({
            **model.get_params(), "subset": "FD001", "split_seed": 0,
            "failure_horizon": FAILURE_HORIZON, "baseline_threshold": BASELINE_THRESHOLD,
            "train_units": len(split.train_unit_ids), "val_units": len(split.val_unit_ids),
            "train_rows": len(train), "val_rows": len(validation),
            "train_positives": int(y_train.sum()), "val_positives": int(y_val.sum()),
        })
        mlflow.log_metrics(metrics)
        mlflow.lightgbm.log_model(model, artifact_path="model", input_example=x_train.iloc[:8])
        print(run.info.run_id, metrics)
        return run.info.run_id


if __name__ == "__main__":
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    train_failure_classifier(Path("data/raw/cmapss"))

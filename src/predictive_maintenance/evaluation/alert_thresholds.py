import argparse
import os
from dataclasses import dataclass
from pathlib import Path

import mlflow
import numpy as np
from sklearn.metrics import confusion_matrix

from predictive_maintenance.data.load import load_train_data
from predictive_maintenance.data.split import apply_unit_split, assert_no_unit_overlap, split_units
from predictive_maintenance.features.pipeline import FeaturePipeline
from predictive_maintenance.models.train_failure_classifier import (
    EXPERIMENT,
    FAILURE_HORIZON,
    classifier_inputs,
)

THRESHOLDS = tuple(i / 20 for i in range(2, 19))
MISSED_READING_COST = 5


@dataclass(frozen=True)
class ThresholdResult:
    threshold: float
    tn: int
    fp: int
    fn: int
    tp: int

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn)

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def false_positive_rate(self) -> float:
        return self.fp / (self.fp + self.tn)


def threshold_results(labels, scores) -> list[ThresholdResult]:
    actual = np.asarray(labels)
    values = np.asarray(scores, dtype=float)
    if actual.ndim != 1 or actual.shape != values.shape or set(actual.tolist()) != {0, 1}:
        raise ValueError("expected aligned scores and binary labels with both classes")
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("expected finite scores in [0, 1]")

    results = []
    for threshold in THRESHOLDS:
        tn, fp, fn, tp = confusion_matrix(actual, values >= threshold, labels=[0, 1]).ravel()
        results.append(ThresholdResult(threshold, int(tn), int(fp), int(fn), int(tp)))
    return results


def select_threshold(results: list[ThresholdResult], missed_cost: int) -> ThresholdResult:
    if missed_cost < 1:
        raise ValueError("missed cost must be at least 1")
    return min(results, key=lambda row: (missed_cost * row.fn + row.fp, -row.threshold))


def analyze(run_id: str, data_dir: Path) -> None:
    client = mlflow.MlflowClient()
    run = client.get_run(run_id)
    experiment = client.get_experiment(run.info.experiment_id)
    if (experiment.name != EXPERIMENT or run.info.status != "FINISHED"
            or run.data.params.get("failure_horizon") != str(FAILURE_HORIZON)):
        raise ValueError("expected a finished FD001 failure-classifier run")
    data = load_train_data(data_dir, subset="FD001")
    split = split_units(data)
    assert_no_unit_overlap(split)
    train, validation = apply_unit_split(data, split)
    inputs, labels = classifier_inputs(validation, FeaturePipeline().fit(train))
    model = mlflow.lightgbm.load_model(f"runs:/{run_id}/model")
    options = threshold_results(labels, model.predict_proba(inputs)[:, 1])
    print("cutoff  recall  precision  false-positive-rate   FN   FP   cost")
    for row in options:
        print(f"{row.threshold:6.2f}  {row.recall:6.2%}  {row.precision:9.2%}"
              f"  {row.false_positive_rate:19.2%}  {row.fn:3d}  {row.fp:3d}"
              f"  {MISSED_READING_COST * row.fn + row.fp:5d}")
    for weight in (1, 3, MISSED_READING_COST, 10):
        selected = select_threshold(options, weight)
        print(f"missed cost {weight}: cutoff {selected.threshold:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    args = parser.parse_args()
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    analyze(args.run_id, Path("data/raw/cmapss"))

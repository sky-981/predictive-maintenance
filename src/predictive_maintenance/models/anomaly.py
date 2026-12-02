from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest

from predictive_maintenance.data.load import SENSOR_COLUMNS, load_train_data
from predictive_maintenance.data.split import apply_unit_split, assert_no_unit_overlap, split_units
from predictive_maintenance.features.pipeline import FeaturePipeline

EARLY_CYCLES = 30
LATE_RUL = 20
SCORE_COLUMNS = [f"{sensor}_roll_mean_5" for sensor in SENSOR_COLUMNS]


@dataclass
class AnomalyDetector:
    pipeline: FeaturePipeline
    forest: IsolationForest

    def score(self, readings: pd.DataFrame) -> pd.Series:
        features = self.pipeline.transform(readings)
        keys = pd.MultiIndex.from_frame(features[["unit_id", "cycle"]])
        values = -self.forest.score_samples(features[SCORE_COLUMNS])
        return pd.Series(values, index=keys, name="anomaly_score")


def fit_anomaly_detector(train: pd.DataFrame) -> AnomalyDetector:
    early = train.loc[train["cycle"] <= EARLY_CYCLES]
    pipeline = FeaturePipeline().fit(early)
    features = pipeline.transform(early)
    # exclude cycle and operating settings so the score reflects FD001 sensor behavior
    forest = IsolationForest(n_estimators=100, random_state=0, n_jobs=2)
    forest.fit(features[SCORE_COLUMNS])
    return AnomalyDetector(pipeline, forest)


def build_anomaly_detector(data_dir: Path, output: Path) -> None:
    data = load_train_data(data_dir, subset="FD001")
    split = split_units(data)
    assert_no_unit_overlap(split)
    train, validation = apply_unit_split(data, split)
    detector = fit_anomaly_detector(train)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(detector, output)

    scores = detector.score(validation)
    windows = validation.set_index(["unit_id", "cycle"]).join(scores)
    early = windows.loc[windows.index.get_level_values("cycle") <= EARLY_CYCLES, "anomaly_score"]
    late = windows.loc[windows["rul_raw"] <= LATE_RUL, "anomaly_score"]
    paired = pd.concat(
        [early.groupby(level="unit_id").median(), late.groupby(level="unit_id").median()],
        axis=1,
        keys=["early", "late"],
    ).dropna()
    print(f"fit rows: {(train['cycle'] <= EARLY_CYCLES).sum()}")
    print(f"early: {len(early)} rows, median {early.median():.6f}")
    print(f"late: {len(late)} rows, median {late.median():.6f}")
    print(f"higher late median: {(paired['late'] > paired['early']).sum()}/{len(paired)} engines")

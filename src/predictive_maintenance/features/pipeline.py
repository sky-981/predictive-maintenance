from pathlib import Path
from typing import Self

import joblib
import pandas as pd

from predictive_maintenance.data.load import CMAPSS_COLUMNS, load_train_data
from predictive_maintenance.data.split import apply_unit_split, assert_no_unit_overlap, split_units
from predictive_maintenance.features.engineer import (
    FeatureConfig,
    fit_feature_config,
    transform_features,
)


class FeaturePipeline:
    def __init__(self) -> None:
        self.config: FeatureConfig | None = None

    def fit(self, train_df: pd.DataFrame) -> Self:
        self.config = fit_feature_config(train_df.loc[:, CMAPSS_COLUMNS])
        return self

    def transform(self, readings: pd.DataFrame) -> pd.DataFrame:
        if self.config is None:
            raise ValueError("fit the pipeline before calling transform")
        # select raw inputs so training labels cannot leak into the serving schema
        return transform_features(readings.loc[:, CMAPSS_COLUMNS], self.config)


def build_pipeline(data_dir: Path, output: Path) -> None:
    labeled = load_train_data(data_dir)
    split = split_units(labeled)
    assert_no_unit_overlap(split)
    train, _ = apply_unit_split(labeled, split)
    pipeline = FeaturePipeline().fit(train)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, output)

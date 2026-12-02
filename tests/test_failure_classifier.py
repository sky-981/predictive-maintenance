import pandas as pd

from predictive_maintenance.data.load import CMAPSS_COLUMNS
from predictive_maintenance.features.pipeline import FeaturePipeline
from predictive_maintenance.models.train_failure_classifier import classifier_inputs


def test_horizon_boundary_aligns_with_features_and_excludes_labels():
    rows = pd.DataFrame(
        [[1, 2, *([20] * 24)], [2, 1, *([40] * 24)], [1, 1, *([10] * 24)]],
        columns=CMAPSS_COLUMNS,
    ).assign(rul_raw=[30, 0, 31], rul=[0, 0, 0], max_cycle=[32, 1, 32])
    inputs, target = classifier_inputs(rows, FeaturePipeline().fit(rows))
    assert target.tolist() == [0, 1, 1]
    assert inputs["sensor_1"].tolist() == [10, 20, 40]
    assert inputs.loc[1, "sensor_1_lag_1"] == 10
    assert pd.isna(inputs.loc[2, "sensor_1_lag_1"])
    assert not {"unit_id", "rul", "rul_raw", "max_cycle"}.intersection(inputs.columns)

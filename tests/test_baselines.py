import pandas as pd

from predictive_maintenance.data.load import CMAPSS_COLUMNS
from predictive_maintenance.features.pipeline import FeaturePipeline
from predictive_maintenance.models.train_rul import baseline_inputs


def test_baselines_share_row_order_and_exclude_future_information():
    rows = pd.DataFrame(
        [[2, 1, *([9] * 24)], [1, 2, *([5] * 24)], [1, 1, *([3] * 24)]],
        columns=CMAPSS_COLUMNS,
    ).assign(rul=[0, 0, 1], rul_raw=[0, 0, 1], max_cycle=[1, 2, 2])
    raw, engineered, target = baseline_inputs(rows, FeaturePipeline().fit(rows))
    assert target.tolist() == [1, 0, 0]
    assert raw["sensor_1"].tolist() == [3, 5, 9]
    pd.testing.assert_frame_equal(raw, engineered[raw.columns])
    assert engineered.loc[1, "sensor_1_lag_1"] == 3
    assert pd.isna(engineered.loc[2, "sensor_1_lag_1"])
    assert not {"unit_id", "max_cycle", "rul_raw", "rul"}.intersection(engineered.columns)

import joblib
import pandas as pd
import pytest

from predictive_maintenance.data.load import CMAPSS_COLUMNS
from predictive_maintenance.features.pipeline import FeaturePipeline


def test_saved_pipeline_on_new_readings(tmp_path):
    train = pd.DataFrame([[1, 1, *([99] * 24)]], columns=CMAPSS_COLUMNS)
    pipeline = FeaturePipeline().fit(train.assign(rul=125))
    path = tmp_path / "pipeline.pkl"
    joblib.dump(pipeline, path)
    restored = joblib.load(path)

    readings = pd.DataFrame([[2, i, *([i] * 24)] for i in range(1, 7)], columns=CMAPSS_COLUMNS)
    first = restored.transform(readings.iloc[:1])
    assert first.shape == (1, 131)
    assert pd.isna(first.loc[0, "sensor_1_lag_1"])

    result = restored.transform(readings)
    pd.testing.assert_frame_equal(result, pipeline.transform(readings.assign(rul=100)))
    assert result.loc[5, "sensor_1_lag_5"] == 1
    assert result.loc[5, "sensor_1_roll_mean_5"] == 4


def test_transform_requires_fit():
    with pytest.raises(ValueError, match="fit"):
        FeaturePipeline().transform(pd.DataFrame())

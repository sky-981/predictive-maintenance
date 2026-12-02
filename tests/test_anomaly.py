import joblib
import pandas as pd

from predictive_maintenance.data.load import CMAPSS_COLUMNS
from predictive_maintenance.models.anomaly import fit_anomaly_detector


def test_detector_ignores_late_fit_rows_and_reloads(tmp_path):
    train = pd.DataFrame(
        [[1, i, *([i / 30] * 24)] for i in range(1, 31)],
        columns=CMAPSS_COLUMNS,
    )
    late = pd.DataFrame([[1, 75, *([100] * 24)]], columns=CMAPSS_COLUMNS)
    detector = fit_anomaly_detector(pd.concat([late, train], ignore_index=True))
    reference = fit_anomaly_detector(train)
    probe = pd.DataFrame(
        [[3, 1, *([100] * 24)], [2, 1, *([0.5] * 24)]],
        columns=CMAPSS_COLUMNS,
    )
    path = tmp_path / "anomaly.pkl"
    joblib.dump(detector, path)
    scores = joblib.load(path).score(probe)
    pd.testing.assert_series_equal(scores, reference.score(probe))
    assert scores.index.tolist() == [(2, 1), (3, 1)]
    assert scores.loc[(3, 1)] > scores.loc[(2, 1)]

import math

import pytest

from predictive_maintenance.evaluation.metrics import cmapss_score, mae, rmse


def test_metrics_on_known_errors():
    assert mae([4, 4], [1, 8]) == 3.5
    assert rmse([4, 4], [1, 8]) == pytest.approx(math.sqrt(12.5))
    assert cmapss_score([20, 20, 20], [7, 30, 20]) == pytest.approx(2 * math.expm1(1))
    assert cmapss_score([20], [30]) > cmapss_score([20], [10])
    assert cmapss_score([20], [20]) == 0


@pytest.mark.parametrize("pred", [[], [3, 4], [[3]], [float("nan")]])
def test_score_rejects_invalid_pairs(pred):
    with pytest.raises(ValueError):
        cmapss_score([3], pred)

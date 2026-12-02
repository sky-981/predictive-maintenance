import pandas as pd
import pytest

from predictive_maintenance.evaluation.error_analysis import residual_table


def test_error_direction_and_alignment_by_engine():
    truth = pd.Series([20, 10], index=[2, 1])
    predictions = pd.Series([15, 17], index=[1, 2])
    result = residual_table(truth, predictions)
    assert result["error"].to_dict() == {1: 5, 2: -3}
    assert result["absolute_error"].to_dict() == {1: 5, 2: 3}
    with pytest.raises(ValueError, match="same engines"):
        residual_table(truth, predictions.iloc[:1])

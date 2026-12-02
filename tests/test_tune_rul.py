import pandas as pd

from predictive_maintenance.data.load import CMAPSS_COLUMNS
from predictive_maintenance.models.tune_rul import last_cycle_inputs


def test_final_cycle_keeps_history_and_orders_engines():
    rows = pd.DataFrame(
        [[2, 2, *([9] * 24)], [1, 2, *([4] * 24)], [2, 1, *([7] * 24)],
         [1, 1, *([3] * 24)]],
        columns=CMAPSS_COLUMNS,
    )
    final = last_cycle_inputs(rows, "history10")
    assert final["sensor_1"].tolist() == [4, 9]
    assert final["sensor_1_lag_1"].tolist() == [3, 7]
    assert "unit_id" not in final

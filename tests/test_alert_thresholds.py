import pytest

from predictive_maintenance.evaluation.alert_thresholds import select_threshold, threshold_results


def test_lower_cutoff_trades_false_alarms_for_fewer_misses():
    rows = threshold_results([0, 0, 1, 1], [0.1, 0.4, 0.4, 0.8])
    baseline = next(row for row in rows if row.threshold == 0.5)
    assert (baseline.fn, baseline.fp, baseline.recall) == (1, 0, 0.5)
    chosen = select_threshold(rows, missed_cost=5)
    assert chosen.threshold == 0.4
    assert (chosen.fn, chosen.fp, chosen.false_positive_rate) == (0, 1, 0.5)


@pytest.mark.parametrize("labels,scores", [([1], [0.4]), ([0, 1], [float("nan"), 0.5])])
def test_threshold_report_requires_valid_binary_inputs(labels, scores):
    with pytest.raises(ValueError):
        threshold_results(labels, scores)

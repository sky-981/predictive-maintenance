import pandas as pd
import pytest
from lightgbm import LGBMRegressor

from predictive_maintenance.explain.shap_explainer import RULExplainer


def test_explanation_reconstructs_prediction_and_ranks_features():
    inputs = pd.DataFrame({"sensor_1": range(40), "sensor_2": [0] * 40})
    model = LGBMRegressor(n_estimators=5, min_child_samples=2, n_jobs=1, verbosity=-1)
    model.fit(inputs, inputs["sensor_1"])
    explainer = RULExplainer(model)
    row = inputs.tail(1)
    terms = explainer.explain(row[["sensor_2", "sensor_1"]])
    assert terms == explainer.explain(row)
    assert terms[:1] == explainer.explain(row, top_k=1)
    assert terms[0]["feature"] == "sensor_1"
    assert terms[0]["direction"] == "increases_rul"
    assert terms[1]["direction"] == "neutral"
    assert explainer.explain(inputs.head(1))[0]["direction"] == "decreases_rul"
    assert explainer.base_value + sum(t["shap_value"] for t in terms) == pytest.approx(
        model.predict(row)[0]
    )
    with pytest.raises(ValueError, match="columns"):
        explainer.explain(row.drop(columns="sensor_2"))
    with pytest.raises(ValueError, match="one feature row"):
        explainer.explain(inputs)
    with pytest.raises(ValueError, match="top_k"):
        explainer.explain(row, top_k=0)

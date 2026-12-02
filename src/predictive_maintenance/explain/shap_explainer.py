from typing import Literal, TypedDict

import numpy as np
import pandas as pd
import shap
from lightgbm import Booster, LGBMRegressor


class FeatureContribution(TypedDict):
    feature: str
    shap_value: float
    direction: Literal["increases_rul", "decreases_rul", "neutral"]


class RULExplainer:
    def __init__(self, model: Booster | LGBMRegressor) -> None:
        booster = model.booster_ if isinstance(model, LGBMRegressor) else model
        self.feature_names = booster.feature_name()
        self._explainer = shap.TreeExplainer(booster, feature_perturbation="tree_path_dependent")

    @property
    def base_value(self) -> float:
        return float(np.asarray(self._explainer.expected_value).item())

    def explain(self, feature_row: pd.DataFrame, top_k: int = 5) -> list[FeatureContribution]:
        if len(feature_row) != 1:
            raise ValueError("expected exactly one feature row")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        if not feature_row.columns.is_unique or set(feature_row.columns) != set(self.feature_names):
            raise ValueError("feature columns must match the trained model")

        # LightGBM uses column positions, even when the input has names.
        ordered = feature_row.loc[:, self.feature_names]
        values = self._explainer.shap_values(ordered)[0]
        contributions: list[FeatureContribution] = []
        for feature, value in zip(self.feature_names, values, strict=True):
            direction: Literal["increases_rul", "decreases_rul", "neutral"] = "neutral"
            if value > 0:
                direction = "increases_rul"
            elif value < 0:
                direction = "decreases_rul"
            contributions.append({"feature": feature, "shap_value": float(value),
                                  "direction": direction})
        return sorted(contributions, key=lambda item: abs(item["shap_value"]), reverse=True)[:top_k]

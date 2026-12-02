import argparse
import math
import os
from pathlib import Path

import mlflow
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from predictive_maintenance.data.load import load_rul_truth, load_test_data
from predictive_maintenance.evaluation.metrics import rmse
from predictive_maintenance.models.tune_rul import last_cycle_inputs


def residual_table(truth: pd.Series, predictions: pd.Series) -> pd.DataFrame:
    if not truth.index.is_unique or not predictions.index.is_unique:
        raise ValueError("expected unique engine IDs")
    if set(truth.index) != set(predictions.index):
        raise ValueError("truth and predictions must cover the same engines")
    rows = pd.DataFrame({"actual": truth, "predicted": predictions}).sort_index()
    rows["error"] = rows["predicted"] - rows["actual"]
    rows["absolute_error"] = rows["error"].abs()
    return rows


def save_plots(rows: pd.DataFrame, path: Path) -> None:
    fig = Figure(figsize=(10, 4.5), layout="constrained")
    FigureCanvasAgg(fig)
    prediction, residual = fig.subplots(1, 2)
    limit = float(rows[["actual", "predicted"]].max().max())
    prediction.scatter(rows["actual"], rows["predicted"], alpha=0.65)
    prediction.plot([0, limit], [0, limit], color="black", linestyle="--")
    prediction.set(xlabel="Actual RUL (cycles)", ylabel="Predicted RUL (cycles)")
    residual.scatter(rows["actual"], rows["error"], alpha=0.65)
    residual.axhline(0, color="black", linestyle="--")
    residual.axvline(20, color="gray", linestyle=":")
    residual.set(xlabel="Actual RUL (cycles)", ylabel="Prediction minus actual (cycles)")
    fig.suptitle("FD001 official test | frozen tuned model")
    fig.savefig(path, dpi=150)


def analyze(data_dir: Path, run_id: str, output: Path) -> None:
    run = mlflow.get_run(run_id)
    if run.info.run_name != "frozen-tuned" or "test_rmse" not in run.data.metrics:
        raise ValueError("expected a frozen tuned model with recorded official test metrics")
    readings = load_test_data(data_dir)
    units = readings["unit_id"].drop_duplicates().sort_values()
    truth = load_rul_truth(data_dir).set_index("unit_id")["rul_truth"]
    model = mlflow.pyfunc.load_model(f"runs:/{run_id}/model")
    predictions = model.predict(last_cycle_inputs(readings, run.data.params["features"]))
    rows = residual_table(truth, pd.Series(predictions, index=pd.Index(units, name="unit_id")))
    if not math.isclose(rmse(rows["actual"], rows["predicted"]), run.data.metrics["test_rmse"]):
        raise ValueError("residuals do not reproduce the frozen official RMSE")
    output.mkdir(parents=True, exist_ok=True)
    rows.to_csv(output / "fd001-residuals.csv")
    save_plots(rows, output / "fd001-residuals.png")
    print(rows.nlargest(6, "absolute_error").round(3))
    for label, group in rows.groupby(pd.cut(rows["actual"], [-1, 20, 60, float("inf")]),
                                     observed=True):
        late = group.loc[group["error"] > 0, "error"]
        print(label, "n", len(group), "MAE", round(group["absolute_error"].mean(), 3),
              "late", len(late), "largest late error", round(late.max(), 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    analyze(Path("data/raw/cmapss"), args.run_id, args.output)

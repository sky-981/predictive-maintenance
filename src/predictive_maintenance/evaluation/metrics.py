import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error


def rmse(y_true, y_pred) -> float:
    return float(mean_squared_error(y_true, y_pred) ** 0.5)


def mae(y_true, y_pred) -> float:
    return float(mean_absolute_error(y_true, y_pred))


def cmapss_score(y_true, y_pred) -> float:
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    if actual.ndim != 1 or actual.shape != predicted.shape or not actual.size:
        raise ValueError("expected matching non-empty vectors")
    if not (np.isfinite(actual).all() and np.isfinite(predicted).all()):
        raise ValueError("RUL values must be finite")
    error = predicted - actual
    # overestimating remaining life can delay maintenance
    return float(np.expm1(np.where(error > 0, error / 10, -error / 13)).sum())

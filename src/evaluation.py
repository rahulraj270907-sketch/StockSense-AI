"""Evaluation metrics shared by every model in the project."""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def directional_accuracy(actual_close, pred_close, prev_close) -> float:
    """Share of days where the predicted direction (UP/DOWN) was correct.

    UP means 'tomorrow's close is higher than today's close'.
    """
    actual_up = np.asarray(actual_close) > np.asarray(prev_close)
    pred_up = np.asarray(pred_close) > np.asarray(prev_close)
    return float((actual_up == pred_up).mean())


def compute_metrics(actual_close, pred_close, prev_close) -> dict:
    """MAE, RMSE, R2, MAPE and directional accuracy for one model on one stock."""
    actual_close = np.asarray(actual_close, dtype=float)
    pred_close = np.asarray(pred_close, dtype=float)
    prev_close = np.asarray(prev_close, dtype=float)

    mae = mean_absolute_error(actual_close, pred_close)
    rmse = np.sqrt(mean_squared_error(actual_close, pred_close))
    r2 = r2_score(actual_close, pred_close)
    mape = np.mean(np.abs((actual_close - pred_close) / actual_close)) * 100

    return {
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "R2": round(r2, 4),
        "MAPE_%": round(mape, 3),
        "directional_accuracy_%": round(
            directional_accuracy(actual_close, pred_close, prev_close) * 100, 2
        ),
    }
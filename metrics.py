"""Reusable metric helpers."""
import numpy as np


def _root_mean_squared_error(y_true, y_pred) -> float:
    errors = np.asarray(y_true) - np.asarray(y_pred)
    return float(np.sqrt(np.mean(errors ** 2)))


def _mean_absolute_error(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def _r2_score(y_true, y_pred) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1.0 if ss_tot == 0 else float(1 - ss_res / ss_tot)


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return {
        "rmse": _root_mean_squared_error(y_true, y_pred),
        "mae": _mean_absolute_error(y_true, y_pred),
        "mape": float(np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 1e-9, None))) * 100),
        "r2": _r2_score(y_true, y_pred),
    }


def aqi_category(aqi: float) -> str:
    if aqi <= 50:
        return "Good"
    if aqi <= 100:
        return "Satisfactory"
    if aqi <= 200:
        return "Moderately polluted"
    if aqi <= 300:
        return "Poor"
    if aqi <= 400:
        return "Very poor"
    return "Severe"
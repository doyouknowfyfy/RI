"""Evaluation metrics (numpy, original balance scale)."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn.metrics import roc_auc_score


def rmse(y_true: np.ndarray, y_pred: np.ndarray, weights: Optional[np.ndarray] = None) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.average((y_true - y_pred) ** 2, weights=weights)))


def mae(y_true: np.ndarray, y_pred: np.ndarray, weights: Optional[np.ndarray] = None) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.average(np.abs(y_true - y_pred), weights=weights))


def mean_tweedie_deviance(y_true: np.ndarray, y_pred: np.ndarray, power: float) -> float:
    """Mean Tweedie deviance, 1 < power < 2 (y_pred must be > 0)."""
    y = np.asarray(y_true, float)
    mu = np.clip(np.asarray(y_pred, float), 1e-12, None)
    p = power
    dev = 2 * (np.power(np.clip(y, 0, None), 2 - p) / ((1 - p) * (2 - p))
               - y * np.power(mu, 1 - p) / (1 - p) + np.power(mu, 2 - p) / (2 - p))
    return float(np.mean(dev))


def safe_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    if labels.size == 0 or np.unique(labels).size < 2 or not np.isfinite(scores).all():
        return float("nan")
    return float(roc_auc_score(labels, scores))


def regression_report(y_true: np.ndarray, y_pred: np.ndarray, tweedie_power: Optional[float] = None) -> Dict[str, float]:
    out = {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "mean_true": float(np.mean(y_true)),
        "mean_pred": float(np.mean(y_pred)),
        "bias": float(np.mean(y_pred) - np.mean(y_true)),
    }
    if tweedie_power is not None:
        out[f"tweedie_dev_p{tweedie_power:g}"] = mean_tweedie_deviance(y_true, y_pred, tweedie_power)
    return out

"""Evaluation metrics for regression and classification tasks."""

__all__ = [
    "HIGHER_IS_BETTER",
    "METRICS",
    "accuracy",
    "mae",
    "memory_capacity",
    "mse",
    "nrmse",
]

from collections.abc import Callable

import numpy as np


def mse(target: np.ndarray, preds: np.ndarray) -> float:
    """Mean squared error, averaged over all time steps and outputs.

    Parameters
    ----------
    target : np.ndarray
        Ground truth of shape (n_samples (N), n_outputs (O)).
    preds : np.ndarray
        Predictions of shape (N, O).

    Returns
    -------
    float
        The MSE.
    """
    return float(np.mean(np.square(preds - target)))


def mae(target: np.ndarray, preds: np.ndarray) -> float:
    """Mean absolute error, averaged over all time steps and outputs.

    Parameters
    ----------
    target : np.ndarray
        Ground truth of shape (n_samples (N), n_outputs (O)).
    preds : np.ndarray
        Predictions of shape (N, O).

    Returns
    -------
    float
        The MAE.
    """
    return float(np.mean(np.abs(preds - target)))


def nrmse(target: np.ndarray, preds: np.ndarray) -> float:
    """Root mean squared error normalized by the root mean square of the target.

    Parameters
    ----------
    target : np.ndarray
        Ground truth of shape (n_samples (N), n_outputs (O)).
    preds : np.ndarray
        Predictions of shape (N, O).

    Returns
    -------
    float
        The NRMSE, i.e. `sqrt(mean((preds - target)^2)) / sqrt(mean(target^2))`.
    """
    norm = np.sqrt(np.mean(np.square(target)))
    return float(np.sqrt(mse(target, preds)) / (norm + 1e-9))


def memory_capacity(target: np.ndarray, preds: np.ndarray) -> float:
    """Memory capacity: sum over delays of the squared correlation coefficients.

    Parameters
    ----------
    target : np.ndarray
        Delayed inputs of shape (n_samples (N), n_delays (K)), one column per delay.
    preds : np.ndarray
        Predictions of shape (N, K).

    Returns
    -------
    float
        The memory capacity, in [0, K].
    """
    return float(
        sum(
            np.corrcoef(target[:, k], preds[:, k])[0, 1] ** 2
            for k in range(target.shape[1])
        )
    )


def accuracy(target: np.ndarray, preds: np.ndarray) -> float:
    """Fraction of correctly classified samples.

    Parameters
    ----------
    target : np.ndarray
        Integer labels of shape (n_samples (N),).
    preds : np.ndarray
        Predicted labels of shape (N,).

    Returns
    -------
    float
        The accuracy, in [0, 1].
    """
    return float(np.mean(preds == target))


METRICS: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "accuracy": accuracy,
    "mae": mae,
    "mc": memory_capacity,
    "mse": mse,
    "nrmse": nrmse,
}
HIGHER_IS_BETTER = {"accuracy", "mc"}

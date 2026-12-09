"""Solvers training a readout on top of the (untrained) reservoir states.

A solver takes a randomly initialized model and a dataset, collects the model's
states on every split, standardizes them with training statistics, fits a readout
and returns the metrics of every split.
"""

__all__ = ["RidgeSolver", "Solver"]

from abc import ABC, abstractmethod

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.preprocessing import StandardScaler

from src.data import ClassificationData, RegressionData
from src.training._metrics import HIGHER_IS_BETTER, METRICS
from src.training._states import collect_sequence_states, collect_states

SPLITS = ("train", "val", "test")

# readout regularization strength -> metric name (e.g., `val_nrmse`) -> value
SolverResults = dict[float, dict[str, float]]


class Solver(ABC):
    """Base class of the solvers.

    Parameters
    ----------
    metrics : tuple[str, ...]
        Names of the metrics to compute, among the keys of `METRICS`. The first one
        is used for model selection, on the validation split.
    device : str | torch.device, optional, default="cpu"
        Device on which to run the model.
    mode : str, optional, default="scan"
        Mode for computing the recurrence, either `scan` or `recurrent`.
    """

    def __init__(
        self,
        metrics: tuple[str, ...],
        device: str | torch.device = "cpu",
        mode: str = "scan",
    ) -> None:
        """
        Raises
        ------
        ValueError
            If a metric in `metrics` is not available.
        """
        unknown = set(metrics) - set(METRICS)
        if unknown:
            raise ValueError(f"Invalid metrics: {unknown}. Options: {set(METRICS)}.")

        self.metrics = tuple(metrics)
        self.device = device
        self.mode = mode

    def _score(
        self,
        features: dict[str, tuple[np.ndarray, np.ndarray]],
        predict,
    ) -> dict[str, float]:
        """Compute every metric on every split.

        Parameters
        ----------
        features : dict[str, tuple[np.ndarray, np.ndarray]]
            States of shape (N, H) and targets of each split.
        predict : Callable[[np.ndarray], np.ndarray]
            Function mapping states to predictions.

        Returns
        -------
        dict[str, float]
            Metrics keyed as `<split>_<metric>`.

        Raises
        ------
        FloatingPointError
            If the predictions on a split are not finite.
        """
        results = {}
        for split, (states, targets) in features.items():
            preds = predict(states).reshape(targets.shape)
            if not np.isfinite(preds).all():
                raise FloatingPointError(f"Non-finite predictions on `{split}`.")
            for metric in self.metrics:
                results[f"{split}_{metric}"] = METRICS[metric](targets, preds)
        return results

    @property
    def selection_metric(self) -> str:
        """Name of the metric used for model selection (e.g., `val_nrmse`)."""
        return f"val_{self.metrics[0]}"

    @property
    def higher_is_better(self) -> bool:
        """Whether higher values of `selection_metric` are better."""
        return self.metrics[0] in HIGHER_IS_BETTER

    @abstractmethod
    def run(
        self,
        model: nn.Module,
        data: RegressionData | ClassificationData,
    ) -> SolverResults:
        """Fit the readout on top of `model` and evaluate it on every split.

        Parameters
        ----------
        model : nn.Module
            The (untrained) model producing the states.
        data : RegressionData | ClassificationData
            The benchmark.

        Returns
        -------
        SolverResults
            Metrics of every split, for every readout configuration.
        """


class RidgeSolver(Solver):
    """Solver fitting a ridge regression readout (with SVD solver).

    Regression benchmarks are solved with `Ridge` on the states of every time step
    after the washout; classification benchmarks with `RidgeClassifier` on states
    pooled over time. The states are computed once and the readout is fitted for
    every regularization strength in `alphas`.

    Parameters
    ----------
    alphas : tuple[float, ...], optional, default=(0.0,)
        Regularization strengths of the readout.
    metrics : tuple[str, ...], optional, default=("nrmse",)
        Names of the metrics to compute. The first one is used for model selection.
    pooling : str, optional, default="last"
        Classification only. How states are pooled over time, `last` or `mean`.
    batch_size : int, optional, default=128
        Classification only. Number of sequences processed at once.
    fit_on : str, optional, default="train"
        Classification only. Split used to fit the readout: `train`, or `trainval`
        for the final retraining on the union of training and validation data (with
        a single, previously selected, regularization strength).
    device : str | torch.device, optional, default="cpu"
        Device on which to run the model.
    mode : str, optional, default="scan"
        Mode for computing the recurrence, either `scan` or `recurrent`.
    """

    def __init__(
        self,
        alphas: tuple[float, ...] = (0.0,),
        metrics: tuple[str, ...] = ("nrmse",),
        pooling: str = "last",
        batch_size: int = 128,
        fit_on: str = "train",
        device: str | torch.device = "cpu",
        mode: str = "scan",
    ) -> None:
        """
        Raises
        ------
        ValueError
            If `fit_on` is neither `train` nor `trainval`.
        ValueError
            If `fit_on` is `trainval` and several `alphas` are given, as they would be
            selected on validation data the readout was fitted on.
        """
        super().__init__(metrics=metrics, device=device, mode=mode)
        if fit_on not in ("train", "trainval"):
            raise ValueError(f"Invalid fit_on: {fit_on}. Options: `train`, `trainval`.")
        if fit_on == "trainval" and len(alphas) > 1:
            raise ValueError("`fit_on='trainval'` requires a single (selected) alpha.")

        self.alphas = tuple(alphas)
        self.pooling = pooling
        self.batch_size = batch_size
        self.fit_on = fit_on

    def _features(
        self,
        model: nn.Module,
        data: RegressionData | ClassificationData,
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Collect the states and targets of every split (plus `trainval`).

        Parameters
        ----------
        model : nn.Module
            The (untrained) model producing the states.
        data : RegressionData | ClassificationData
            The benchmark.

        Returns
        -------
        dict[str, tuple[np.ndarray, np.ndarray]]
            States of shape (N, H) and targets of shape (N, O) (regression) or (N,)
            (classification), for each split.
        """
        if isinstance(data, RegressionData):
            return {
                split: collect_sequence_states(
                    model, getattr(data, split), self.device, self.mode
                )
                for split in SPLITS
            }

        features = {
            split: collect_states(
                model,
                getattr(data, split),
                self.device,
                self.pooling,
                self.batch_size,
                self.mode,
            )
            for split in SPLITS
        }
        features["trainval"] = tuple(
            np.concatenate(arrays)
            for arrays in zip(features["train"], features["val"], strict=True)
        )
        return features

    @torch.no_grad()
    def run(
        self,
        model: nn.Module,
        data: RegressionData | ClassificationData,
    ) -> SolverResults:
        """Fit a ridge readout for every regularization strength and evaluate it.

        Parameters
        ----------
        model : nn.Module
            The (untrained) model producing the states.
        data : RegressionData | ClassificationData
            The benchmark.

        Returns
        -------
        SolverResults
            Metrics of every split, for every regularization strength in `alphas`.

        Raises
        ------
        ValueError
            If `fit_on` is `trainval` for a regression benchmark.
        """
        is_regression = isinstance(data, RegressionData)
        if is_regression and self.fit_on != "train":
            raise ValueError("`fit_on='trainval'` is for classification only.")

        model.to(self.device).eval()
        features = self._features(model, data)

        scaler = StandardScaler().fit(features[self.fit_on][0])
        features = {s: (scaler.transform(x), y) for s, (x, y) in features.items()}
        fit_states, fit_targets = features[self.fit_on]
        features.pop("trainval", None)

        results = {}
        estimator = Ridge if is_regression else RidgeClassifier
        # NumPy < 2.3 built against Apple Accelerate raises spurious floating-point
        # warnings in matmul on recent Apple chips; real failures are caught in
        # `_score`, which checks that the predictions are finite
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            for alpha in self.alphas:
                readout = estimator(alpha=alpha, solver="svd")
                readout.fit(fit_states, fit_targets)
                results[alpha] = self._score(features, readout.predict)

        return results

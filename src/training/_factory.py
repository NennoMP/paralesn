"""Construction of the solver used in the paper for each benchmark."""

__all__ = ["make_solver"]

import torch

from src.data import DATASETS
from src.training._solvers import RidgeSolver, Solver


def make_solver(
    dataset: str,
    alphas: tuple[float, ...] = (0.0,),
    device: str | torch.device = "cpu",
    **kwargs,
) -> Solver:
    """Build the solver used in the paper for a benchmark.

    This is a `RidgeSolver` computing the benchmark's metrics (the first one being
    used for model selection).

    Parameters
    ----------
    dataset : str
        Name of the benchmark, one of the keys of `DATASETS`.
    alphas : tuple[float, ...], optional, default=(0.0,)
        Regularization strengths of the ridge readout.
    device : str | torch.device, optional, default="cpu"
        Device on which to run the model.

    Any additional keyword argument is forwarded to the solver (e.g., `batch_size`
    or `fit_on`).

    Returns
    -------
    Solver
        The solver.
    """
    return RidgeSolver(
        alphas=alphas, metrics=DATASETS[dataset].metrics, device=device, **kwargs
    )

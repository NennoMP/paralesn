"""Evaluation of a hyperparameter configuration over multiple random initializations."""

__all__ = ["evaluate", "summarize"]

from collections.abc import Callable
from typing import Any

import numpy as np
import torch.nn as nn
from threadpoolctl import threadpool_limits

from src.data import ClassificationData, RegressionData
from src.paralesn import build_paralesn
from src.training._solvers import SPLITS, Solver, SolverResults
from src.utils import set_seed, track_emissions


def summarize(
    runs: list[SolverResults],
    selection_metric: str,
    higher_is_better: bool,
    measures: list[dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Average the results of multiple runs and select the best readout.

    Metrics are averaged across runs separately for each readout configuration
    (e.g., regularization strength), then the configuration with the best mean
    `selection_metric` is selected.

    Parameters
    ----------
    runs : list[SolverResults]
        Results of each run, as returned by `Solver.run`.
    selection_metric : str
        Metric used to select the readout configuration (e.g., `val_nrmse`).
    higher_is_better : bool
        Whether higher values of `selection_metric` are better.
    measures : list[dict[str, float]], optional, default=None
        Efficiency measures of each run (e.g., from `track_emissions`).

    Returns
    -------
    dict[str, Any]
        Selected regularization strength under `reg`, plus
        mean and standard deviation of every metric and measure, keyed as
        `<name>` and `<name>_std`.
    """
    stats = {}
    for reg in runs[0]:
        names = runs[0][reg].keys()
        values = {name: [run[reg][name] for run in runs] for name in names}
        stats[reg] = {
            **{name: float(np.mean(v)) for name, v in values.items()},
            **{f"{name}_std": float(np.std(v)) for name, v in values.items()},
        }

    select = max if higher_is_better else min
    best_reg = select(stats, key=lambda reg: stats[reg][selection_metric])
    summary = {"reg": best_reg, **stats[best_reg]}

    for name in (measures or [{}])[0]:
        values = [m[name] for m in measures]
        summary[name] = float(np.mean(values))
        summary[f"{name}_std"] = float(np.std(values))

    return summary


def evaluate(
    hparams: dict[str, Any],
    data: RegressionData | ClassificationData,
    solver: Solver,
    n_runs: int = 10,
    seed: int = 0,
    model_fn: Callable[[dict[str, Any]], nn.Module] = build_paralesn,
    log_carbon: bool = False,
    thread_limit: int | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Evaluate a hyperparameter configuration over `n_runs` random initializations.

    Run `i` seeds every random number generator with `seed + i`, builds a model with
    `model_fn` and fits the readout with `solver`. Results are then averaged with
    `summarize`.

    Parameters
    ----------
    hparams : dict[str, Any]
        Hyperparameters of the model. `in_size` is set from `data`.
    data : RegressionData | ClassificationData
        The benchmark.
    solver : Solver
        The solver fitting and evaluating the readout.
    n_runs : int, optional, default=10
        Number of random initializations.
    seed : int, optional, default=0
        Seed of the first run.
    model_fn : Callable[[dict[str, Any]], nn.Module], optional, default=build_paralesn
        Function building a model from the hyperparameters.
    log_carbon : bool, optional, default=False
        Whether to measure duration, energy and emissions of each run.
    thread_limit : int, optional, default=None
        Maximum number of threads used by BLAS libraries (e.g., for the readout).
        If None, no limit is applied.
    verbose : bool, optional, default=True
        Whether to print the results of each run.

    Returns
    -------
    dict[str, Any]
        Summary of the runs, see `summarize`.
    """
    hparams = {**hparams, "in_size": data.in_size}

    runs, measures = [], []
    for i in range(n_runs):
        set_seed(seed + i)
        model = model_fn(hparams)
        with threadpool_limits(limits=thread_limit), track_emissions(log_carbon) as m:
            results = solver.run(model, data)
        runs.append(results)
        measures.append(m)

        if verbose:
            best = summarize(
                [results], solver.selection_metric, solver.higher_is_better
            )
            metrics = ", ".join(
                f"{k}: {v:.4f}"
                for k, v in best.items()
                if k.split("_")[0] in SPLITS and not k.endswith("_std")
            )
            print(f"[{data.name}] Run {i + 1}/{n_runs} (reg={best['reg']}) - {metrics}")

    return summarize(
        runs, solver.selection_metric, solver.higher_is_better, measures=measures
    )

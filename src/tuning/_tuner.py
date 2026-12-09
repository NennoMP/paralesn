"""Model selection via Weights & Biases sweeps."""

__all__ = ["Tuner", "fetch_best_hparams"]

from collections.abc import Callable
from typing import Any

import torch.nn as nn
import wandb

from src.data import ClassificationData, RegressionData
from src.paralesn import build_paralesn
from src.training import Solver, evaluate
from src.tuning._config import WandbConfig


class Tuner:
    """Hyperparameter search on a benchmark with Weights & Biases sweeps.

    Every configuration proposed by the sweep is evaluated with `evaluate` over
    `n_runs` random initializations, and the averaged metrics are logged to the
    project ``<project_prefix>-<data.name>`` of the configured entity. The sweep
    optimizes the solver's selection metric on the validation split.

    Parameters
    ----------
    data : RegressionData | ClassificationData
        The benchmark.
    solver : Solver
        The solver fitting and evaluating the readout.
    wandb_config : WandbConfig, optional, default=None
        Weights & Biases settings. If None, they are loaded with `WandbConfig.load`.
    fixed_hparams : dict[str, Any], optional, default=None
        Hyperparameters shared by every configuration (e.g., `n_units`), added to
        the sweep as constant parameters.
    n_runs : int, optional, default=10
        Number of random initializations per configuration.
    seed : int, optional, default=0
        Seed of the first initialization.
    model_fn : Callable[[dict[str, Any]], nn.Module], optional, default=build_paralesn
        Function building a model from the hyperparameters.
    log_carbon : bool, optional, default=False
        Whether to measure and log duration, energy and emissions.
    thread_limit : int, optional, default=None
        Maximum number of threads used by BLAS libraries. If None, no limit.
    """

    def __init__(
        self,
        data: RegressionData | ClassificationData,
        solver: Solver,
        wandb_config: WandbConfig | None = None,
        fixed_hparams: dict[str, Any] | None = None,
        n_runs: int = 10,
        seed: int = 0,
        model_fn: Callable[[dict[str, Any]], nn.Module] = build_paralesn,
        log_carbon: bool = False,
        thread_limit: int | None = None,
    ) -> None:
        self.data = data
        self.solver = solver
        self.wandb_config = wandb_config or WandbConfig.load()
        self.fixed_hparams = fixed_hparams or {}
        self.n_runs = n_runs
        self.seed = seed
        self.model_fn = model_fn
        self.log_carbon = log_carbon
        self.thread_limit = thread_limit

    def _objective(self) -> None:
        """Evaluate the configuration proposed by the sweep and log the results."""
        with wandb.init() as run:
            hparams = dict(run.config)
            print(f"\nEvaluating configuration: {hparams}")
            summary = evaluate(
                hparams,
                self.data,
                self.solver,
                n_runs=self.n_runs,
                seed=self.seed,
                model_fn=self.model_fn,
                log_carbon=self.log_carbon,
                thread_limit=self.thread_limit,
            )
            run.log(summary)

    @property
    def project(self) -> str:
        """Name of the Weights & Biases project of the benchmark."""
        return self.wandb_config.project(self.data.name)

    def run(
        self,
        sweep: dict[str, Any],
        count: int | None = None,
        sweep_id: str | None = None,
    ) -> str:
        """Create (or resume) a sweep and evaluate configurations with an agent.

        Parameters
        ----------
        sweep : dict[str, Any]
            Weights & Biases sweep configuration (`method`, `parameters`, ...). The
            `metric` entry is set from the solver.
        count : int, optional, default=None
            Number of configurations to evaluate. If None, run until the sweep is
            exhausted (grid search) or stopped.
        sweep_id : str, optional, default=None
            ID of an existing sweep to resume. If None, a new sweep is created.

        Returns
        -------
        str
            The ID of the sweep.
        """
        entity = self.wandb_config.entity
        if sweep_id is None:
            sweep = {
                **sweep,
                "metric": {
                    "name": self.solver.selection_metric,
                    "goal": "maximize" if self.solver.higher_is_better else "minimize",
                },
                "parameters": {
                    **sweep["parameters"],
                    **{k: {"value": v} for k, v in self.fixed_hparams.items()},
                },
            }
            sweep_id = wandb.sweep(sweep, entity=entity, project=self.project)

        wandb.agent(
            sweep_id,
            function=self._objective,
            entity=entity,
            project=self.project,
            count=count,
        )
        return sweep_id


def fetch_best_hparams(
    project: str,
    metric: str,
    higher_is_better: bool,
    entity: str | None = None,
    sweep_id: str | None = None,
) -> dict[str, Any]:
    """Retrieve the hyperparameters of the best run of a project (or sweep).

    Parameters
    ----------
    project : str
        Name of the Weights & Biases project.
    metric : str
        Name of the logged metric used to rank runs (e.g., `val_nrmse`).
    higher_is_better : bool
        Whether higher values of `metric` are better.
    entity : str, optional, default=None
        Username or team owning the project. If None, the default entity is used.
    sweep_id : str, optional, default=None
        If given, only runs of this sweep are considered.

    Returns
    -------
    dict[str, Any]
        Configuration of the best run, with the selected regularization strength
        of the readout under `reg`.

    Raises
    ------
    ValueError
        If no finished run has logged `metric`.
    """
    api = wandb.Api()
    path = f"{entity}/{project}" if entity else project
    runs = api.sweep(f"{path}/{sweep_id}").runs if sweep_id else api.runs(path)
    runs = [r for r in runs if r.state == "finished" and metric in r.summary]
    if not runs:
        raise ValueError(f"No finished run of `{path}` has logged `{metric}`.")

    select = max if higher_is_better else min
    best = select(runs, key=lambda r: r.summary[metric])
    return {**best.config, "reg": best.summary.get("reg")}

"""Registry of the benchmarks used in the paper, loadable by name."""

__all__ = ["DATASETS", "DatasetSpec", "load_dataset"]

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from src.data._classification import load_ucr
from src.data._containers import ClassificationData, RegressionData
from src.data._regression import (
    load_ett,
    load_lorenz96,
    load_mackey_glass,
    load_memcap,
    load_memory,
    load_narma,
)


@dataclass(frozen=True)
class DatasetSpec:
    """Description of a benchmark.

    Attributes
    ----------
    kind : str
        Either `regression` (memory-based and forecasting tasks) or
        `classification`.
    loader : Callable[..., RegressionData | ClassificationData]
        Function loading the benchmark; it accepts the `root` keyword argument.
    metrics : tuple[str, ...]
        Metrics reported for the benchmark. The first one is used for model
        selection.
    n_units : int, optional, default=128
        Number of reservoir units used in the paper.
    """

    kind: str
    loader: Callable[..., RegressionData | ClassificationData]
    metrics: tuple[str, ...]
    n_units: int = 128


_ERRORS = ("nrmse", "mse", "mae")
_CLASSIFICATION = ("accuracy",)

DATASETS: dict[str, DatasetSpec] = {
    # memory-based tasks
    "memcap": DatasetSpec("regression", load_memcap, ("mc",)),
    "ctxor5": DatasetSpec("regression", partial(load_memory, "ctxor", 5), _ERRORS),
    "ctxor10": DatasetSpec("regression", partial(load_memory, "ctxor", 10), _ERRORS),
    "sinmem10": DatasetSpec("regression", partial(load_memory, "sinmem", 10), _ERRORS),
    "sinmem20": DatasetSpec("regression", partial(load_memory, "sinmem", 20), _ERRORS),
    # forecasting tasks
    "lorenz25": DatasetSpec("regression", partial(load_lorenz96, 25), _ERRORS),
    "lorenz50": DatasetSpec("regression", partial(load_lorenz96, 50), _ERRORS),
    "mg1": DatasetSpec("regression", partial(load_mackey_glass, 1), _ERRORS),
    "mg84": DatasetSpec("regression", partial(load_mackey_glass, 84), _ERRORS),
    "narma10": DatasetSpec("regression", partial(load_narma, 10), _ERRORS),
    "narma30": DatasetSpec("regression", partial(load_narma, 30), _ERRORS),
    "etth1": DatasetSpec("regression", partial(load_ett, "ETTh1"), _ERRORS),
    "etth2": DatasetSpec("regression", partial(load_ett, "ETTh2"), _ERRORS),
    "ettm1": DatasetSpec("regression", partial(load_ett, "ETTm1"), _ERRORS),
    "ettm2": DatasetSpec("regression", partial(load_ett, "ETTm2"), _ERRORS),
    # time series classification tasks (UCR/UEA)
    **{
        name.lower(): DatasetSpec(
            "classification", partial(load_ucr, name), _CLASSIFICATION, n_units=1024
        )
        for name in ("Blink", "FaultDetectionA", "FordA", "FordB", "StarLightCurves")
    },
}


def load_dataset(
    name: str,
    root: str | Path = "data",
    **kwargs,
) -> RegressionData | ClassificationData:
    """Load a benchmark by name, generating or downloading it if needed.

    Parameters
    ----------
    name : str
        Name of the benchmark, one of the keys of `DATASETS`.
    root : str | Path, optional, default="data"
        Root directory of the datasets.

    Any additional keyword argument is forwarded to the benchmark's loader.

    Returns
    -------
    RegressionData | ClassificationData
        The train-validation-test splits of the benchmark.

    Raises
    ------
    ValueError
        If `name` is not a registered benchmark.
    """
    if name not in DATASETS:
        raise ValueError(f"Invalid dataset: {name}. Options are {sorted(DATASETS)}.")
    return DATASETS[name].loader(root=root, **kwargs)

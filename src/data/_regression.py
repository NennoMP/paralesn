"""Loading of the memory-based and forecasting (regression) benchmarks.

The ctXOR, SinMem, NARMA, Mackey-Glass and ETT series used in the paper are shipped
with the repository (under `datasets/`). The Lorenz96 and memory capacity series are
generated once from a seed and cached as ``.npz`` files (under `data/`), so that
every run sees exactly the same data.
"""

__all__ = [
    "load_ett",
    "load_lorenz96",
    "load_mackey_glass",
    "load_memcap",
    "load_memory",
    "load_narma",
]

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data._containers import RegressionData, SequenceSplit
from src.data._paths import DATA_DIR, DATASETS_DIR
from src.data._synthetic import generate_lorenz96, generate_memcap

ETT_FEATURES = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]


def _cached(path: Path, generate: Callable[[], dict[str, np.ndarray]]) -> dict:
    """Load arrays from `path`, generating and saving them first if missing.

    Parameters
    ----------
    path : Path
        Path of the ``.npz`` cache file.
    generate : Callable[[], dict[str, np.ndarray]]
        Function returning the arrays to cache, by name.

    Returns
    -------
    dict
        The cached arrays, by name.
    """
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **generate())
    with np.load(path) as data:
        return dict(data)


def _read_series(path: Path) -> np.ndarray:
    """Read a series shipped with the repository.

    Parameters
    ----------
    path : Path
        Path of a header-less ``.csv`` file with one time step per row.

    Returns
    -------
    np.ndarray
        The series, of shape (T, C) with one column per ``.csv`` column.

    Raises
    ------
    FileNotFoundError
        If `path` does not exist (e.g., a delay not used in the paper).
    """
    if not path.exists():
        raise FileNotFoundError(f"Series not found: {path}.")
    return pd.read_csv(path, header=None).to_numpy(dtype=np.float64)


def _to_tensor(a: np.ndarray) -> torch.Tensor:
    """Convert a (T,) or (T, F) array into a float tensor of shape (1, T, F)."""
    a = np.asarray(a, dtype=np.float32)
    if a.ndim == 1:
        a = a[:, None]
    return torch.from_numpy(a).unsqueeze(0)


def _split_series(
    name: str,
    x: np.ndarray,
    y: np.ndarray,
    splits: tuple[int, int, int],
    washouts: tuple[int, int, int],
    horizon: int = 0,
) -> RegressionData:
    """Split a single long series into contiguous train-validation-test segments.

    In each segment `[start, end)`, inputs are `x[start : end - horizon]` and
    targets are `y[start + washout + horizon : end]`, so that the target aligned
    with input time step `t` is `y[t + horizon]` and the first `washout` steps of
    each segment have no target.

    Parameters
    ----------
    name : str
        Name of the benchmark.
    x : np.ndarray
        Input series of shape (T,) or (T, F).
    y : np.ndarray
        Target series of shape (T,) or (T, O).
    splits : tuple[int, int, int]
        Lengths of the training, validation and test segments.
    washouts : tuple[int, int, int]
        Washout length of each segment.
    horizon : int, optional, default=0
        Forecasting horizon, i.e. how many steps ahead the target is.

    Returns
    -------
    RegressionData
        The train-validation-test splits.
    """
    assert sum(splits) <= len(x), f"Series too short ({len(x)}) for {splits}."
    bounds = np.cumsum([0, *splits])
    segments = [
        SequenceSplit(
            x=_to_tensor(x[start : end - horizon]),
            y=_to_tensor(y[start + washout + horizon : end]),
        )
        for start, end, washout in zip(bounds[:-1], bounds[1:], washouts, strict=True)
    ]
    return RegressionData(name, *segments)


def load_memory(
    task: str,
    delay: int,
    root: str | Path = DATASETS_DIR,
    washout: int = 200,
    splits: tuple[int, int, int] = (4000, 1000, 1000),
) -> RegressionData:
    """Load the ctXOR [1]_ or SinMem [2]_ memory-based task used in the paper.

    The input is `x[t] ~ U(-0.8, 0.8)`. For ctXOR, the target is
    `y[t] = sign(r) * |r|^2` with `r = x[t - d - 1] * x[t - d]`; for SinMem, it is
    `y[t] = sin(pi * x[t - d])`, with `d` = `delay`.

    Parameters
    ----------
    task : str
        Either `ctxor` or `sinmem`.
    delay : int
        Delay of the task (5 and 10 for ctXOR, 10 and 20 for SinMem).
    root : str | Path, optional, default=DATASETS_DIR
        Directory of the shipped series (`memory/<task><delay>.csv` files).
    washout : int, optional, default=200
        Washout length, applied to each split.
    splits : tuple[int, int, int], optional, default=(4000, 1000, 1000)
        Lengths of the training, validation and test splits.

    Returns
    -------
    RegressionData
        The train-validation-test splits, with inputs of shape (1, T, 1) and
        targets of shape (1, T - `washout`, 1).

    Raises
    ------
    ValueError
        If `task` is neither `ctxor` nor `sinmem`.

    References
    ----------
    .. [1] Verstraeten, David, et al. "Memory versus non-linearity in reservoirs."
       International Joint Conference on Neural Networks (IJCNN). IEEE, 2010.
    .. [2] Inubushi, Masanobu, and Kazuyuki Yoshimura. "Reservoir computing beyond
       memory-nonlinearity trade-off." Scientific Reports 7.1 (2017): 10199.
    """
    if task not in ("ctxor", "sinmem"):
        raise ValueError(f"Invalid task: {task}. Options are `ctxor` or `sinmem`.")

    data = _read_series(Path(root) / "memory" / f"{task}{delay}.csv")
    return _split_series(
        f"{task}{delay}", data[:, 0], data[:, 1], splits, (washout,) * 3
    )


def load_narma(
    order: int,
    root: str | Path = DATASETS_DIR,
    washout: int = 200,
    splits: tuple[int, int, int] = (5000, 2500, 2500),
) -> RegressionData:
    """Load the NARMA task of the given order used in the paper.

    The input is `x[t] ~ U(0, 0.5)` and the target follows

        y[t] = 0.3 * y[t-1] + 0.01 * y[t-1] * sum_{i=1}^{d} y[t-i]
               + 1.5 * x[t-d] * x[t-1] + 0.1,

    with `d` = `order`.

    Parameters
    ----------
    order : int
        Order of the system (10 and 30 in the paper).
    root : str | Path, optional, default=DATASETS_DIR
        Directory of the shipped series (`forecasting/narma<order>.csv` files).
    washout : int, optional, default=200
        Washout length, applied to each split.
    splits : tuple[int, int, int], optional, default=(5000, 2500, 2500)
        Lengths of the training, validation and test splits.

    Returns
    -------
    RegressionData
        The train-validation-test splits, with inputs of shape (1, T, 1) and
        targets of shape (1, T - `washout`, 1).
    """
    data = _read_series(Path(root) / "forecasting" / f"narma{order}.csv")
    return _split_series(
        f"narma{order}", data[:, 0], data[:, 1], splits, (washout,) * 3
    )


def load_mackey_glass(
    horizon: int,
    root: str | Path = DATASETS_DIR,
    washout: int = 200,
    splits: tuple[int, int, int] = (5000, 2500, 2500),
) -> RegressionData:
    """Load the Mackey-Glass [1]_ forecasting task with the given horizon.

    The series is the (unit-time sampled) Mackey-Glass system with delay 17,
    squashed as `tanh(x - 1)`. The target aligned with input time step `t` is the
    series at `t + horizon`.

    Parameters
    ----------
    horizon : int
        Forecasting horizon (1 and 84 in the paper).
    root : str | Path, optional, default=DATASETS_DIR
        Directory of the shipped series (`forecasting/mackey_glass.csv` file).
    washout : int, optional, default=200
        Washout length, applied to each split.
    splits : tuple[int, int, int], optional, default=(5000, 2500, 2500)
        Lengths of the training, validation and test segments.

    Returns
    -------
    RegressionData
        The train-validation-test splits, with inputs of shape (1, T, 1) and
        targets of shape (1, T - `washout`, 1), where T is the segment length minus
        `horizon`.

    References
    ----------
    .. [1] Jaeger, Herbert, and Harald Haas. "Harnessing nonlinearity: Predicting
       chaotic systems and saving energy in wireless communication." Science
       304.5667 (2004): 78-80.
    """
    x = _read_series(Path(root) / "forecasting" / "mackey_glass.csv")[:, 0]
    return _split_series(f"mg{horizon}", x, x, splits, (washout,) * 3, horizon)


def load_lorenz96(
    horizon: int,
    root: str | Path = DATA_DIR,
    washout: int = 200,
    n_steps: int = 200,
    n_series: int = 128,
    seed: int = 0,
) -> RegressionData:
    """Load the Lorenz96 forecasting task with the given horizon.

    Each split contains `n_series` independent 5-dimensional trajectories. The
    reservoir is fed `washout + n_steps` steps of each trajectory and, after the
    washout, has to predict the state `horizon` steps ahead.

    Parameters
    ----------
    horizon : int
        Forecasting horizon (25 and 50 in the paper).
    root : str | Path, optional, default=DATA_DIR
        Directory where the generated trajectories are cached.
    washout : int, optional, default=200
        Washout length.
    n_steps : int, optional, default=200
        Number of predicted time steps per trajectory.
    n_series : int, optional, default=128
        Number of trajectories per split (B).
    seed : int, optional, default=0
        Seed used to generate the trajectories.

    Returns
    -------
    RegressionData
        The train-validation-test splits, with inputs of shape (B, `washout` +
        `n_steps`, 5) and targets of shape (B, `n_steps`, 5).
    """
    length = washout + n_steps + horizon
    path = Path(root) / "synthetic" / f"lorenz96_len{length}_seed{seed}.npz"
    data = _cached(
        path,
        lambda: {
            "x": generate_lorenz96(n_series=3 * n_series, length=length, seed=seed)
        },
    )
    x = torch.from_numpy(data["x"]).float()

    splits = [
        SequenceSplit(x=s[:, : washout + n_steps], y=s[:, washout + horizon :])
        for s in x.split(n_series, dim=0)
    ]
    return RegressionData(f"lorenz{horizon}", *splits)


def load_memcap(
    root: str | Path = DATA_DIR,
    max_delay: int = 200,
    washout: int = 100,
    splits: tuple[int, int, int] = (5000, 1000, 1000),
    seed: int = 0,
) -> RegressionData:
    """Load the memory capacity task.

    Parameters
    ----------
    root : str | Path, optional, default=DATA_DIR
        Directory where the generated series is cached.
    max_delay : int, optional, default=200
        Maximum delay (K); one target per delay 1, ..., K.
    washout : int, optional, default=100
        Washout length, applied to each split.
    splits : tuple[int, int, int], optional, default=(5000, 1000, 1000)
        Lengths of the training, validation and test splits.
    seed : int, optional, default=0
        Seed used to generate the series.

    Returns
    -------
    RegressionData
        The train-validation-test splits, with inputs of shape (1, T, 1) and
        targets of shape (1, T - `washout`, K).
    """
    path = Path(root) / "synthetic" / f"memcap{max_delay}_seed{seed}.npz"
    data = _cached(
        path,
        lambda: dict(
            zip(
                ("x", "y"),
                generate_memcap(length=sum(splits), max_delay=max_delay, seed=seed),
                strict=True,
            )
        ),
    )
    return _split_series("memcap", data["x"], data["y"], splits, (washout,) * 3)


def load_ett(
    name: str,
    horizon: int = 192,
    root: str | Path = DATASETS_DIR,
    washout: int = 500,
) -> RegressionData:
    """Load an ETT dataset [1]_ for multivariate, `horizon`-steps-ahead forecasting.

    Following the standard protocol, the data is split into 12/4/4 months, each
    feature is z-scored with training statistics, and the normalized training data
    is clipped to [-10, 10]. The washout is applied to the training split only, as
    validation and test sequences are not used to fit the readout.

    Parameters
    ----------
    name : str
        One of `ETTh1`, `ETTh2`, `ETTm1` or `ETTm2`.
    horizon : int, optional, default=192
        Forecasting horizon.
    root : str | Path, optional, default=DATASETS_DIR
        Directory of the shipped series (`forecasting/<name>.csv` files).
    washout : int, optional, default=500
        Washout length of the training split.

    Returns
    -------
    RegressionData
        The train-validation-test splits, with inputs of shape (1, T, 7) and
        targets of shape (1, T_y, 7).

    Raises
    ------
    ValueError
        If `name` is not a valid ETT dataset.

    References
    ----------
    .. [1] Zhou, Haoyi, et al. "Informer: Beyond efficient transformer for long
       sequence time-series forecasting." AAAI Conference on Artificial
       Intelligence. 2021.
    """
    if name not in ("ETTh1", "ETTh2", "ETTm1", "ETTm2"):
        raise ValueError(f"Invalid ETT dataset: {name}.")

    df = pd.read_csv(Path(root) / "forecasting" / f"{name}.csv")[ETT_FEATURES]
    month = 30 * 24 * (4 if name.startswith("ETTm") else 1)  # steps per month
    splits = (12 * month, 4 * month, 4 * month)
    bounds = np.cumsum([0, *splits])

    train = df.iloc[: bounds[1]]
    mean, std = train.mean(axis=0), train.std(axis=0, ddof=0)
    data = ((df.iloc[: bounds[-1]] - mean) / std).to_numpy()
    data[: bounds[1]] = np.clip(data[: bounds[1]], -10.0, 10.0)

    return _split_series(
        f"{name.lower()}", data, data, splits, (washout, 0, 0), horizon
    )

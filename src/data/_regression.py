"""Loading of the memory-based and forecasting (regression) benchmarks.

Synthetic series are generated once from a seed and cached as ``.npz`` files under
`root`, so that every run sees exactly the same data. Real-world series (ETT) are
downloaded on first use.
"""

__all__ = [
    "download_ett",
    "load_ett",
    "load_lorenz96",
    "load_mackey_glass",
    "load_memcap",
    "load_memory",
    "load_narma",
]

import urllib.request
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data._containers import RegressionData, SequenceSplit
from src.data._synthetic import (
    generate_ctxor,
    generate_lorenz96,
    generate_mackey_glass,
    generate_memcap,
    generate_narma,
    generate_sinmem,
)

ETT_URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/{}.csv"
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
    root: str | Path = "data",
    washout: int = 200,
    splits: tuple[int, int, int] = (4000, 1000, 1000),
    seed: int = 0,
) -> RegressionData:
    """Load the ctXOR or SinMem memory-based task.

    Parameters
    ----------
    task : str
        Either `ctxor` or `sinmem`.
    delay : int
        Delay of the task (5 and 10 for ctXOR, 10 and 20 for SinMem in the paper).
    root : str | Path, optional, default="data"
        Root directory of the datasets.
    washout : int, optional, default=200
        Washout length, applied to each split.
    splits : tuple[int, int, int], optional, default=(4000, 1000, 1000)
        Lengths of the training, validation and test splits.
    seed : int, optional, default=0
        Seed used to generate the series.

    Returns
    -------
    RegressionData
        The train-validation-test splits, with inputs of shape (1, T, 1) and
        targets of shape (1, T - `washout`, 1).

    Raises
    ------
    ValueError
        If `task` is neither `ctxor` nor `sinmem`.
    """
    generators = {"ctxor": generate_ctxor, "sinmem": generate_sinmem}
    if task not in generators:
        raise ValueError(f"Invalid task: {task}. Options are `ctxor` or `sinmem`.")

    path = Path(root) / "synthetic" / f"{task}{delay}_seed{seed}.npz"
    data = _cached(
        path,
        lambda: dict(
            zip(
                ("x", "y"),
                generators[task](length=sum(splits), delay=delay, seed=seed),
                strict=True,
            )
        ),
    )
    return _split_series(f"{task}{delay}", data["x"], data["y"], splits, (washout,) * 3)


def load_narma(
    order: int,
    root: str | Path = "data",
    washout: int = 200,
    splits: tuple[int, int, int] = (5000, 2500, 2500),
    seed: int = 0,
) -> RegressionData:
    """Load the NARMA task of the given order.

    Parameters
    ----------
    order : int
        Order of the system (10 and 30 in the paper).
    root : str | Path, optional, default="data"
        Root directory of the datasets.
    washout : int, optional, default=200
        Washout length, applied to each split.
    splits : tuple[int, int, int], optional, default=(5000, 2500, 2500)
        Lengths of the training, validation and test splits.
    seed : int, optional, default=0
        Seed used to generate the series.

    Returns
    -------
    RegressionData
        The train-validation-test splits, with inputs of shape (1, T, 1) and
        targets of shape (1, T - `washout`, 1).
    """
    path = Path(root) / "synthetic" / f"narma{order}_seed{seed}.npz"
    data = _cached(
        path,
        lambda: dict(
            zip(
                ("x", "y"),
                generate_narma(length=sum(splits), order=order, seed=seed),
                strict=True,
            )
        ),
    )
    return _split_series(f"narma{order}", data["x"], data["y"], splits, (washout,) * 3)


def load_mackey_glass(
    horizon: int,
    root: str | Path = "data",
    washout: int = 200,
    splits: tuple[int, int, int] = (5000, 2500, 2500),
    seed: int = 0,
) -> RegressionData:
    """Load the Mackey-Glass forecasting task with the given horizon.

    The target aligned with input time step `t` is the series at `t + horizon`.

    Parameters
    ----------
    horizon : int
        Forecasting horizon (1 and 84 in the paper).
    root : str | Path, optional, default="data"
        Root directory of the datasets.
    washout : int, optional, default=200
        Washout length, applied to each split.
    splits : tuple[int, int, int], optional, default=(5000, 2500, 2500)
        Lengths of the training, validation and test segments.
    seed : int, optional, default=0
        Seed used to generate the series.

    Returns
    -------
    RegressionData
        The train-validation-test splits, with inputs of shape (1, T, 1) and
        targets of shape (1, T - `washout`, 1), where T is the segment length minus
        `horizon`.
    """
    path = Path(root) / "synthetic" / f"mackey_glass_seed{seed}.npz"
    data = _cached(
        path, lambda: {"x": generate_mackey_glass(length=sum(splits), seed=seed)}
    )
    return _split_series(
        f"mg{horizon}", data["x"], data["x"], splits, (washout,) * 3, horizon
    )


def load_lorenz96(
    horizon: int,
    root: str | Path = "data",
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
    root : str | Path, optional, default="data"
        Root directory of the datasets.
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
    root: str | Path = "data",
    max_delay: int = 200,
    washout: int = 100,
    splits: tuple[int, int, int] = (5000, 1000, 1000),
    seed: int = 0,
) -> RegressionData:
    """Load the memory capacity task.

    Parameters
    ----------
    root : str | Path, optional, default="data"
        Root directory of the datasets.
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


def download_ett(name: str, root: str | Path = "data") -> Path:
    """Download an ETT dataset [1]_ (if not already available).

    Parameters
    ----------
    name : str
        One of `ETTh1`, `ETTh2`, `ETTm1` or `ETTm2`.
    root : str | Path, optional, default="data"
        Root directory of the datasets.

    Returns
    -------
    Path
        Path of the downloaded ``.csv`` file.

    References
    ----------
    .. [1] Zhou, Haoyi, et al. "Informer: Beyond efficient transformer for long
       sequence time-series forecasting." AAAI Conference on Artificial
       Intelligence. 2021.
    """
    path = Path(root) / "ett" / f"{name}.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {name} to {path}...")
        urllib.request.urlretrieve(ETT_URL.format(name), path)
    return path


def load_ett(
    name: str,
    horizon: int = 192,
    root: str | Path = "data",
    washout: int = 500,
) -> RegressionData:
    """Load an ETT dataset for multivariate, `horizon`-steps-ahead forecasting.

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
    root : str | Path, optional, default="data"
        Root directory of the datasets.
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
    """
    if name not in ("ETTh1", "ETTh2", "ETTm1", "ETTm2"):
        raise ValueError(f"Invalid ETT dataset: {name}.")

    df = pd.read_csv(download_ett(name, root))[ETT_FEATURES]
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

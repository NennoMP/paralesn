"""Generators of the synthetic benchmarks that are not shipped as files.

The Lorenz96 and memory capacity series are generated on the fly, deterministically
given `seed`, and returned as NumPy arrays.
"""

__all__ = ["generate_lorenz96", "generate_memcap"]

import numpy as np
from scipy.integrate import odeint


def generate_lorenz96(
    n_series: int = 128,
    length: int = 400,
    n_vars: int = 5,
    forcing: float = 8.0,
    dt: float = 0.01,
    seed: int = 0,
) -> np.ndarray:
    """Generate a batch of independent Lorenz96 trajectories [1]_.

    Each trajectory integrates (with `scipy.integrate.odeint`)

        dx_i/dt = (x_{i+1} - x_{i-2}) * x_{i-1} - x_i + F,   i = 1, ..., N,

    with cyclic indices, starting from `x_i(0) ~ U(F - 0.5, F + 0.5)`.

    Parameters
    ----------
    n_series : int, optional, default=128
        Number of independent trajectories (B).
    length : int, optional, default=400
        Number of time steps (T) of each trajectory.
    n_vars : int, optional, default=5
        Number of variables (N).
    forcing : float, optional, default=8.0
        Forcing term F.
    dt : float, optional, default=0.01
        Sampling step.
    seed : int, optional, default=0
        Seed of the random number generator.

    Returns
    -------
    np.ndarray
        Trajectories of shape (B, T, N).

    References
    ----------
    .. [1] Lorenz, Edward N. "Predictability: A problem partly solved." Proc.
       Seminar on Predictability. Vol. 1. No. 1. 1996.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(length) * dt

    def lorenz96(x: np.ndarray, _: float) -> np.ndarray:
        return (np.roll(x, -1) - np.roll(x, 2)) * np.roll(x, 1) - x + forcing

    trajectories = [
        odeint(lorenz96, forcing + rng.uniform(-0.5, 0.5, size=n_vars), t)
        for _ in range(n_series)
    ]
    return np.stack(trajectories, axis=0)


def generate_memcap(
    length: int = 7000,
    max_delay: int = 200,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate the memory capacity (MemCap) task [1]_.

    The input is `x[t] ~ U(-0.8, 0.8)` and the k-th target is the input delayed by k
    steps, `y_k[t] = x[t - k]`, for k = 1, ..., `max_delay`. The input is generated
    with `max_delay` extra leading samples, so that every target is well defined.

    Parameters
    ----------
    length : int, optional, default=7000
        Number of time steps (T).
    max_delay : int, optional, default=200
        Maximum delay (K).
    seed : int, optional, default=0
        Seed of the random number generator.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Input sequence of shape (T,) and target sequences of shape (T, K).

    References
    ----------
    .. [1] Jaeger, Herbert. "Short term memory in echo state networks." GMD Report
       152 (2002).
    """
    rng = np.random.default_rng(seed)
    u = rng.uniform(-0.8, 0.8, size=length + max_delay)

    x = u[max_delay:]
    y = np.stack(
        [u[max_delay - k : max_delay - k + length] for k in range(1, max_delay + 1)],
        axis=1,
    )
    return x, y

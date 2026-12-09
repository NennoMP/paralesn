"""Generators of the synthetic memory-based and forecasting benchmarks.

All generators are deterministic given `seed` and return NumPy arrays. Equations
follow Appendix E of the paper.
"""

__all__ = [
    "generate_ctxor",
    "generate_lorenz96",
    "generate_mackey_glass",
    "generate_memcap",
    "generate_narma",
    "generate_sinmem",
]

import numpy as np
from scipy.integrate import odeint


def generate_ctxor(
    length: int = 6000,
    delay: int = 5,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate the continuous-time XOR (ctXOR) task [1]_.

    The input is `x[t] ~ U(-0.8, 0.8)` and the target is
    `y[t] = sign(r[t - d]) * |r[t - d]|^2`, with `r[t - d] = x[t - d - 1] * x[t - d]`
    and `d` = `delay`. Targets that would require inputs before the start of the
    sequence are set to 0 (they fall within the washout).

    Parameters
    ----------
    length : int, optional, default=6000
        Number of time steps (T).
    delay : int, optional, default=5
        Delay `d` of the task.
    seed : int, optional, default=0
        Seed of the random number generator.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Input and target sequences, both of shape (T,).

    References
    ----------
    .. [1] Verstraeten, David, et al. "Memory versus non-linearity in reservoirs."
       International Joint Conference on Neural Networks (IJCNN). IEEE, 2010.
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(-0.8, 0.8, size=length)

    y = np.zeros(length)
    r = x[: length - delay - 1] * x[1 : length - delay]  # r[t - d], t >= d + 1
    y[delay + 1 :] = np.sign(r) * np.abs(r) ** 2

    return x, y


def generate_sinmem(
    length: int = 6000,
    delay: int = 10,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate the sine memory (SinMem) task [1]_.

    The input is `x[t] ~ U(-0.8, 0.8)` and the target is `y[t] = sin(pi * x[t - d])`,
    with `d` = `delay`. The first `d` targets are set to 0 (they fall within the
    washout).

    Parameters
    ----------
    length : int, optional, default=6000
        Number of time steps (T).
    delay : int, optional, default=10
        Delay `d` of the task.
    seed : int, optional, default=0
        Seed of the random number generator.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Input and target sequences, both of shape (T,).

    References
    ----------
    .. [1] Inubushi, Masanobu, and Kazuyuki Yoshimura. "Reservoir computing beyond
       memory-nonlinearity trade-off." Scientific Reports 7.1 (2017): 10199.
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(-0.8, 0.8, size=length)

    y = np.zeros(length)
    y[delay:] = np.sin(np.pi * x[: length - delay])

    return x, y


def generate_narma(
    length: int = 10000,
    order: int = 10,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate the Non-linear Auto-Regressive Moving Average (NARMA) task.

    The input is `x[t] ~ U(0, 0.5)` and the target follows

        y[t] = 0.3 * y[t-1] + 0.01 * y[t-1] * sum_{i=1}^{d} y[t-i]
               + 1.5 * x[t-d] * x[t-1] + 0.1,

    with `d` = `order`. The first `d` targets are set to 0.

    Parameters
    ----------
    length : int, optional, default=10000
        Number of time steps (T).
    order : int, optional, default=10
        Order `d` of the system (e.g., 10 for NARMA10, 30 for NARMA30).
    seed : int, optional, default=0
        Seed of the random number generator.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Input and target sequences, both of shape (T,).
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 0.5, size=length)

    y = np.zeros(length)
    for t in range(order, length):
        y[t] = (
            0.3 * y[t - 1]
            + 0.01 * y[t - 1] * np.sum(y[t - order : t])
            + 1.5 * x[t - order] * x[t - 1]
            + 0.1
        )

    return x, y


def generate_mackey_glass(
    length: int = 10000,
    tau: int = 17,
    dt: float = 0.1,
    transient: int = 1000,
    seed: int = 0,
) -> np.ndarray:
    """Generate a Mackey-Glass time series [1]_.

    The delay differential equation

        dx/dt = 0.2 * x(t - tau) / (1 + x(t - tau)^10) - 0.1 * x(t)

    is integrated with a 4th-order Runge-Kutta scheme (the delayed term is held
    fixed within each step), sampled every unit of time, and squashed as
    `tanh(x - 1)` following [1]_. The initial history is constant and equal to
    `1.2 + eps`, with `eps ~ U(-0.1, 0.1)`.

    Parameters
    ----------
    length : int, optional, default=10000
        Number of (unit-time) samples (T) returned.
    tau : int, optional, default=17
        Delay of the system.
    dt : float, optional, default=0.1
        Integration step. Must divide 1.
    transient : int, optional, default=1000
        Number of initial (unit-time) samples discarded.
    seed : int, optional, default=0
        Seed of the random number generator.

    Returns
    -------
    np.ndarray
        The time series, of shape (T,).

    References
    ----------
    .. [1] Jaeger, Herbert, and Harald Haas. "Harnessing nonlinearity: Predicting
       chaotic systems and saving energy in wireless communication." Science
       304.5667 (2004): 78-80.
    """
    rng = np.random.default_rng(seed)
    sub = int(round(1 / dt))
    hist = int(round(tau / dt))
    n_steps = (length + transient) * sub

    x = np.empty(hist + n_steps + 1)
    x[: hist + 1] = 1.2 + rng.uniform(-0.1, 0.1)

    def f(x_t: float, x_tau: float) -> float:
        return 0.2 * x_tau / (1 + x_tau**10) - 0.1 * x_t

    for t in range(hist, hist + n_steps):
        x_tau = x[t - hist]
        k1 = f(x[t], x_tau)
        k2 = f(x[t] + 0.5 * dt * k1, x_tau)
        k3 = f(x[t] + 0.5 * dt * k2, x_tau)
        k4 = f(x[t] + dt * k3, x_tau)
        x[t + 1] = x[t] + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    series = x[hist + 1 :: sub][transient : transient + length]
    return np.tanh(series - 1)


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

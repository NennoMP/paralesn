"""Utilities for reproducible and measurable experiments."""

__all__ = ["set_seed", "track_emissions"]

import random
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed the Python, NumPy and PyTorch random number generators.

    Parameters
    ----------
    seed : int
        The seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@contextmanager
def track_emissions(enabled: bool = True) -> Iterator[dict[str, float]]:
    """Measure duration, energy and CO2 emissions of the enclosed code.

    Measurements rely on CodeCarbon and are written into the yielded dictionary
    when the context exits, under the keys `duration` (s), `energy` (kWh) and
    `emissions` (kg CO2eq). If `enabled` is False, the dictionary stays empty.

    Parameters
    ----------
    enabled : bool, optional, default=True
        Whether to track emissions.

    Yields
    ------
    dict[str, float]
        Dictionary filled with the measurements on exit.
    """
    measures: dict[str, float] = {}
    if not enabled:
        yield measures
        return

    from codecarbon import EmissionsTracker  # slow import, only when needed

    tracker = EmissionsTracker(log_level="error", save_to_file=False)
    tracker.start()
    try:
        yield measures
    finally:
        tracker.stop()
        data = tracker.final_emissions_data
        measures.update(
            duration=data.duration,
            energy=data.energy_consumed,
            emissions=data.emissions,
        )

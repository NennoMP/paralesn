"""Collection of the reservoir states fed to the readout."""

__all__ = ["collect_sequence_states", "collect_states"]

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.data import SequenceSplit


@torch.no_grad()
def collect_sequence_states(
    model: nn.Module,
    split: SequenceSplit,
    device: str | torch.device = "cpu",
    mode: str = "scan",
) -> tuple[np.ndarray, np.ndarray]:
    """Run `model` over the sequences of a regression split and align states/targets.

    The first `split.washout` states of each sequence are discarded, then states and
    targets are flattened over sequences and time.

    Parameters
    ----------
    model : nn.Module
        Model mapping inputs of shape (n_series (B), seq_len (T), n_features (F)) to
        states of shape (B, T, n_states (H)).
    split : SequenceSplit
        Inputs of shape (B, T, F) and targets of shape (B, T_y, n_outputs (O)).
    device : str | torch.device, optional, default="cpu"
        Device on which to run the model.
    mode : str, optional, default="scan"
        Mode for computing the recurrence, either `scan` or `recurrent`.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        States of shape (B * T_y, H) and targets of shape (B * T_y, O).
    """
    states = model(split.x.to(device), mode=mode)[:, split.washout :]
    states = states.reshape(-1, states.shape[-1]).cpu().numpy()
    targets = split.y.reshape(-1, split.y.shape[-1]).numpy()
    return states, targets


@torch.no_grad()
def collect_states(
    model: nn.Module,
    dataset: Dataset,
    device: str | torch.device = "cpu",
    pooling: str = "last",
    batch_size: int = 128,
    mode: str = "scan",
) -> tuple[np.ndarray, np.ndarray]:
    """Run `model` over a classification dataset and pool the states over time.

    Parameters
    ----------
    model : nn.Module
        Model mapping inputs of shape (batch_size (B), seq_len (T), n_features (F))
        to states of shape (B, T, n_states (H)).
    dataset : Dataset
        Dataset yielding `(x, y)` pairs, with `x` of shape (T, F) and `y` an
        integer label.
    device : str | torch.device, optional, default="cpu"
        Device on which to run the model.
    pooling : str, optional, default="last"
        How states are pooled over time: `last` keeps the state at the last time
        step, `mean` averages the states over all time steps.
    batch_size : int, optional, default=128
        Number of sequences processed at once.
    mode : str, optional, default="scan"
        Mode for computing the recurrence, either `scan` or `recurrent`.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Pooled states of shape (n_samples (N), H) and labels of shape (N,).

    Raises
    ------
    ValueError
        If `pooling` is neither `last` nor `mean`.
    """
    if pooling not in ("last", "mean"):
        raise ValueError(f"Invalid pooling: {pooling}. Options are `last` or `mean`.")

    states, targets = [], []
    for x, y in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        out = model(x.to(device), mode=mode)
        out = out[:, -1] if pooling == "last" else out.mean(dim=1)
        states.append(out.cpu())
        targets.append(y)

    return torch.cat(states).numpy(), torch.cat(targets).numpy()

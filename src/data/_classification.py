"""Loading of the time series classification benchmarks (UCR/UEA archive)."""

__all__ = ["load_ucr"]

from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import TensorDataset

from src.data._containers import ClassificationData
from src.data._paths import DATA_DIR


def _stratified_split(
    x: torch.Tensor,
    y: torch.Tensor,
    val_split: float,
    seed: int,
) -> tuple[TensorDataset, TensorDataset]:
    """Split a labelled dataset into stratified training and validation subsets.

    Parameters
    ----------
    x : torch.Tensor
        Input sequences of shape (n_samples (N), seq_len (T), n_features (F)).
    y : torch.Tensor
        Integer labels of shape (N,).
    val_split : float
        Fraction of samples assigned to the validation subset.
    seed : int
        Seed of the split.

    Returns
    -------
    tuple[TensorDataset, TensorDataset]
        Training and validation subsets.
    """
    train_idx, val_idx = train_test_split(
        np.arange(len(y)), test_size=val_split, stratify=y.numpy(), random_state=seed
    )
    return (
        TensorDataset(x[train_idx], y[train_idx]),
        TensorDataset(x[val_idx], y[val_idx]),
    )


def load_ucr(
    name: str,
    root: str | Path = DATA_DIR,
    val_split: float = 0.3,
    seed: int = 42,
) -> ClassificationData:
    """Load a dataset from the UCR/UEA archive [1]_ (downloaded on first use).

    The official train-test split is used, and a stratified validation subset is
    held out from the training data. String labels are mapped to integers.

    Parameters
    ----------
    name : str
        Name of the dataset in the archive (e.g., `FordA`, `Blink`).
    root : str | Path, optional, default=DATA_DIR
        Directory where the archive is downloaded (under `ucr/`).
    val_split : float, optional, default=0.3
        Fraction of the training data held out for validation.
    seed : int, optional, default=42
        Seed of the train-validation split.

    Returns
    -------
    ClassificationData
        The train-validation-test splits, with inputs of shape (T, F) per sample.

    References
    ----------
    .. [1] Dau, Hoang Anh, et al. "The UCR time series archive." IEEE/CAA Journal of
       Automatica Sinica 6.6 (2019): 1293-1305.
    """
    from aeon.datasets import load_classification  # slow import, only when needed

    path = str(Path(root) / "ucr")
    x_train, y_train = load_classification(name, split="train", extract_path=path)
    x_test, y_test = load_classification(name, split="test", extract_path=path)

    encoder = LabelEncoder().fit(y_train)

    def to_tensors(x: np.ndarray, y: np.ndarray) -> tuple[torch.Tensor, ...]:
        # (N, F, T) -> (N, T, F)
        x = torch.tensor(np.asarray(x), dtype=torch.float32).transpose(1, 2)
        return x, torch.tensor(encoder.transform(y), dtype=torch.long)

    x_train, y_train = to_tensors(x_train, y_train)
    x_test, y_test = to_tensors(x_test, y_test)
    train, val = _stratified_split(x_train, y_train, val_split, seed)

    return ClassificationData(
        name=name.lower(),
        train=train,
        val=val,
        test=TensorDataset(x_test, y_test),
        in_size=x_train.shape[-1],
        n_classes=len(encoder.classes_),
    )

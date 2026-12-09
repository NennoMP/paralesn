"""Containers holding the train-validation-test splits of a benchmark."""

__all__ = ["ClassificationData", "RegressionData", "SequenceSplit"]

from dataclasses import dataclass

from torch import Tensor
from torch.utils.data import ConcatDataset, Dataset


@dataclass
class SequenceSplit:
    """One split of a sequence-to-sequence (regression) benchmark.

    The target sequence may be shorter than the input one: the first
    `T - T_y` (washout) time steps of the input are used only to warm up the
    reservoir, and the targets are aligned with the last `T_y` time steps.

    Attributes
    ----------
    x : Tensor
        Input sequences of shape (n_series (B), seq_len (T), n_features (F)).
    y : Tensor
        Target sequences of shape (B, T_y, n_outputs (O)), with T_y <= T.
    """

    x: Tensor
    y: Tensor

    @property
    def washout(self) -> int:
        """Number of leading time steps without a target (`T - T_y`)."""
        return self.x.shape[1] - self.y.shape[1]


@dataclass
class RegressionData:
    """Train-validation-test splits of a memory-based or forecasting benchmark.

    Attributes
    ----------
    name : str
        Name of the benchmark.
    train, val, test : SequenceSplit
        Training, validation and test splits.
    """

    name: str
    train: SequenceSplit
    val: SequenceSplit
    test: SequenceSplit

    @property
    def in_size(self) -> int:
        """Number of input features (F)."""
        return self.train.x.shape[-1]

    @property
    def out_size(self) -> int:
        """Number of target features (O)."""
        return self.train.y.shape[-1]


@dataclass
class ClassificationData:
    """Train-validation-test splits of a sequence classification benchmark.

    Each dataset yields `(x, y)` pairs, with `x` of shape (seq_len (T),
    n_features (F)) and `y` an integer class label.

    Attributes
    ----------
    name : str
        Name of the benchmark.
    train, val, test : Dataset
        Training, validation and test splits.
    in_size : int
        Number of input features (F).
    n_classes : int
        Number of classes.
    """

    name: str
    train: Dataset
    val: Dataset
    test: Dataset
    in_size: int
    n_classes: int

    @property
    def trainval(self) -> Dataset:
        """Union of the training and validation splits, for the final retraining."""
        return ConcatDataset([self.train, self.val])

__all__ = [
    "DATASETS",
    "ClassificationData",
    "DatasetSpec",
    "RegressionData",
    "SequenceSplit",
    "download_ett",
    "generate_ctxor",
    "generate_lorenz96",
    "generate_mackey_glass",
    "generate_memcap",
    "generate_narma",
    "generate_sinmem",
    "load_dataset",
    "load_ett",
    "load_lorenz96",
    "load_mackey_glass",
    "load_memcap",
    "load_memory",
    "load_narma",
    "load_ucr",
]

from src.data._classification import load_ucr
from src.data._containers import ClassificationData, RegressionData, SequenceSplit
from src.data._registry import DATASETS, DatasetSpec, load_dataset
from src.data._regression import (
    download_ett,
    load_ett,
    load_lorenz96,
    load_mackey_glass,
    load_memcap,
    load_memory,
    load_narma,
)
from src.data._synthetic import (
    generate_ctxor,
    generate_lorenz96,
    generate_mackey_glass,
    generate_memcap,
    generate_narma,
    generate_sinmem,
)

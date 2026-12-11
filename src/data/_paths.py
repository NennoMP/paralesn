"""Default locations of the benchmark data, relative to the repository root."""

__all__ = ["DATASETS_DIR", "DATA_DIR"]

from pathlib import Path

_REPOSITORY = Path(__file__).resolve().parents[2]

# series used in the paper, shipped with the repository
DATASETS_DIR = _REPOSITORY / "datasets"
# generated and downloaded data (Lorenz96, MemCap, UCR/UEA), created on first use
DATA_DIR = _REPOSITORY / "data"

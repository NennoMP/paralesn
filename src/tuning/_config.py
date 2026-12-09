"""Loading of the Weights & Biases settings and of the sweep search spaces."""

__all__ = ["WandbConfig", "load_sweep"]

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_WANDB_CONFIG = Path(__file__).parents[2] / "configs" / "wandb.yaml"


@dataclass
class WandbConfig:
    """Weights & Biases settings used for model selection.

    Settings are read from a YAML file (``configs/wandb.yaml`` by default), and the
    environment variables `WANDB_ENTITY` and `WANDB_PROJECT_PREFIX`, if set, take
    precedence over it. Credentials are never stored here: authenticate once with
    ``wandb login`` or by setting `WANDB_API_KEY`.

    Attributes
    ----------
    entity : str, optional, default=None
        Username or team owning the projects. If None, the default entity of the
        logged-in account is used.
    project_prefix : str, optional, default="paralesn"
        Prefix of the project names; the project of a benchmark is named
        ``<project_prefix>-<dataset>``.
    """

    entity: str | None = None
    project_prefix: str = "paralesn"

    @classmethod
    def load(cls, path: str | Path | None = None) -> "WandbConfig":
        """Load the settings from a YAML file, overridden by environment variables.

        Parameters
        ----------
        path : str | Path, optional, default=None
            Path of the YAML file. If None, ``configs/wandb.yaml`` is used when it
            exists, otherwise the defaults.

        Returns
        -------
        WandbConfig
            The settings.
        """
        if path is None and DEFAULT_WANDB_CONFIG.exists():
            path = DEFAULT_WANDB_CONFIG

        settings = {}
        if path is not None:
            settings = yaml.safe_load(Path(path).read_text()) or {}

        for key in ("entity", "project_prefix"):
            env_value = os.environ.get(f"WANDB_{key.upper()}")
            if env_value:
                settings[key] = env_value

        return cls(**settings)

    def project(self, dataset: str) -> str:
        """Return the name of the project of a benchmark.

        Parameters
        ----------
        dataset : str
            Name of the benchmark.

        Returns
        -------
        str
            The project name, ``<project_prefix>-<dataset>``.
        """
        return f"{self.project_prefix}-{dataset}"


def load_sweep(path: str | Path) -> tuple[dict[str, Any], tuple[float, ...]]:
    """Load a sweep search space from a YAML file.

    The file has two top-level keys: `sweep`, a Weights & Biases sweep
    configuration (method, parameters, ...), and `alphas`, the regularization
    strengths of the readout evaluated within every run.

    Parameters
    ----------
    path : str | Path
        Path of the YAML file.

    Returns
    -------
    tuple[dict[str, Any], tuple[float, ...]]
        The sweep configuration and the regularization strengths.
    """
    config = yaml.safe_load(Path(path).read_text())
    return config["sweep"], tuple(config.get("alphas", (0.0,)))

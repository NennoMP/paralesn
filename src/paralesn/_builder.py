"""Construction of ParalESN from a flat dictionary of hyperparameters."""

__all__ = ["build_paralesn"]

from typing import Any

import numpy as np

from src.paralesn.layers import MixerConfig, ReservoirConfig
from src.paralesn.model import ParalESN

# flat hyperparameter name -> default value, for a single (Reservoir -> Mixer) layer
LAYER_HPARAMS = {
    # reservoir
    "leaky": 1.0,
    "rho_min": 0.0,
    "rho_max": 1.0,
    "phase_min": 0.0,
    "phase_max": 2 * np.pi,
    "bias_scaling": 1.0,
    # mixer
    "mix_scaling": 1.0,
    "mix_bias_scaling": 0.0,
    "kernel_size": 3,
}


def _layer_configs(hparams: dict[str, Any]) -> tuple[ReservoirConfig, MixerConfig]:
    """Build the reservoir and mixer configurations of a layer.

    Each (min, max) range is clamped so that min <= max, which allows sampling the
    two extremes independently during model selection.

    Parameters
    ----------
    hparams : dict[str, Any]
        Hyperparameters of the layer, keyed as in `LAYER_HPARAMS`.

    Returns
    -------
    tuple[ReservoirConfig, MixerConfig]
        Configurations of the reservoir and of the mixing layer.
    """
    rho_max, phase_max = hparams["rho_max"], hparams["phase_max"]
    reservoir = ReservoirConfig(
        leaky=hparams["leaky"],
        rho=(min(hparams["rho_min"], rho_max), rho_max),
        phase=(min(hparams["phase_min"], phase_max), phase_max),
        bias_scaling=hparams["bias_scaling"],
    )
    mixer = MixerConfig(
        in_scaling=hparams["mix_scaling"],
        bias_scaling=hparams["mix_bias_scaling"],
        kernel_size=int(hparams["kernel_size"]),
    )
    return reservoir, mixer


def build_paralesn(hparams: dict[str, Any]) -> ParalESN:
    """Build a ParalESN from a flat dictionary of hyperparameters.

    This is the format used by model selection (e.g., Weights & Biases sweeps). The
    recognized keys are:

    - `in_size`, `n_units`, `n_layers` (default 1) and `concat` (default False);
    - per-layer keys for the first layer: `leaky`, `rho_min`, `rho_max`,
      `phase_min`, `phase_max`, `bias_scaling` (reservoir) and `mix_scaling`,
      `mix_bias_scaling`, `kernel_size` (mixer);
    - the same per-layer keys prefixed by `inter_` for layers l > 1. A missing
      `inter_` key falls back to the corresponding first-layer value.

    Missing first-layer keys take the defaults in `LAYER_HPARAMS`. Any other key
    (e.g., the readout regularization `reg`) is ignored.

    Parameters
    ----------
    hparams : dict[str, Any]
        Flat dictionary of hyperparameters.

    Returns
    -------
    ParalESN
        The randomly initialized model.
    """
    first = {k: hparams.get(k, v) for k, v in LAYER_HPARAMS.items()}
    inter = {k: hparams.get(f"inter_{k}", first[k]) for k in LAYER_HPARAMS}

    reservoir_config, mixer_config = _layer_configs(first)
    inter_reservoir_config, inter_mixer_config = _layer_configs(inter)

    return ParalESN(
        concat=bool(hparams.get("concat", False)),
        n_layers=int(hparams.get("n_layers", 1)),
        in_size=int(hparams["in_size"]),
        n_units=int(hparams["n_units"]),
        reservoir_config=reservoir_config,
        inter_reservoir_config=inter_reservoir_config,
        mixer_config=mixer_config,
        inter_mixer_config=inter_mixer_config,
    )

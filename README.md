<div align="center">

# ParalESN: Enabling parallel information processing in Reservoir Computing

[![arXiv](https://img.shields.io/badge/arXiv-2601.22296-b31b1b.svg)](https://arxiv.org/abs/2601.22296)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Paper-yellow)](https://huggingface.co/papers/2601.22296)

![code-quality](https://github.com/nennomp/research-code-template/actions/workflows/code-quality.yml/badge.svg)
[![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/nennomp/research-code-template)

</div>

This repository contains the official code for the paper:

```
ParalESN: Enabling parallel information processing in Reservoir Computing,
Matteo Pinna, Giacomo Lagomarsini, Andrea Ceni, Claudio Gallicchio,
International Conference on Machine Learning (ICML), 2026.
```

## Abstract
Reservoir Computing (RC) has established itself as an efficient paradigm for temporal processing. However, its scalability remains severely constrained by the need to process temporal data sequentially and the prohibitive memory footprint of high-dimensional reservoirs. To address these limitations, we revisit RC through the lens of structured operators and state space modeling, introducing Parallel Echo State Network (ParalESN). Leveraging diagonal linear recurrence in the complex domain, ParalESN enables parallel processing of temporal data and the construction of efficient, high-dimensional reservoirs. A thorough theoretical analysis demonstrates that the Echo State Property and the universality guarantees of traditional Echo State Networks are preserved, while also admitting an equivalent representation of arbitrary linear reservoirs in the complex diagonal form. Empirically, ParalESN achieves competitive predictive accuracy with traditional RC and with fully trainable sequence models, while delivering computational savings by orders of magnitude. Overall, ParalESN offers a scalable and principled pathway for integrating RC within the deep learning landscape.

<div align="center">
<img src="assets/paralesn.png?raw=true" alt="ParalESN" title="ParalESN">
</div>

## Setup
To install the required dependencies:
```
conda create -n paralesn python=3.12
conda activate paralesn
pip install -e .
```
For development (linting, formatting), install the extras and the git hooks:
```
pip install -e ".[dev]"
pre-commit install
```

## Repository structure
```
configs/
├── wandb.yaml             # Weights & Biases entity / project naming for model selection
├── sweeps/                # search spaces (Table 9) of shallow and deep ParalESN
└── hparams/               # hyperparameter configurations to evaluate
datasets/                  # series used in the paper (ctXOR, SinMem, MG, NARMA, ETT)
notebooks/
├── forecasting.ipynb      # memory-based and forecasting tasks (Tables 1-2)
└── classification.ipynb   # time series classification (Table 3)
scripts/                   # command-line entry points (data, evaluation, tuning)
src/
├── paralesn/              # the model
├── data/                  # loading, generation, download and preprocessing of the benchmarks
├── training/              # readout solvers, metrics and multi-run evaluation
├── tuning/                # model selection with Weights & Biases sweeps
└── utils/
```

## Data
The memory-based, forecasting and time series classification benchmarks of the paper
are available by name through `src.data.load_dataset`:

| Group | Benchmarks | Source |
| --- | --- | --- |
| Memory-based | `ctxor5`, `ctxor10`, `sinmem10`, `sinmem20` | `datasets/memory/` |
| Memory-based | `memcap` | generated |
| Forecasting | `mg1`, `mg84`, `narma10`, `narma30` | `datasets/forecasting/` |
| Forecasting | `etth1`, `etth2`, `ettm1`, `ettm2` | `datasets/forecasting/` ([ETDataset](https://github.com/zhouhaoyi/ETDataset)) |
| Forecasting | `lorenz25`, `lorenz50` | generated |
| Time series classification | `blink`, `faultdetectiona`, `forda`, `fordb`, `starlightcurves` | downloaded ([UCR/UEA archive](https://www.timeseriesclassification.com)) |

The series shipped in `datasets/` are exactly those used in the paper. The memory
capacity and Lorenz96 series are generated from a fixed seed following Appendix E of
the paper, and the UCR/UEA datasets are downloaded; both are cached in `data/` on first
use. To prepare them upfront:
```
python -m scripts.prepare_data            # or e.g. `python -m scripts.prepare_data lorenz25 forda`
```

## Evaluation
A configuration is evaluated over multiple random initializations of the reservoir: the
states are standardized with training statistics and fed to a ridge readout, and metrics
are averaged across runs. When the readout regularization `reg` is not fixed, the best
value on the validation split is selected.
```python
from src.data import load_dataset
from src.training import evaluate, make_solver

hparams = {"n_units": 128, "leaky": 0.9, "rho_min": 0.5, "rho_max": 0.9, "kernel_size": 3}
results = evaluate(
    hparams,
    load_dataset("narma10"),
    make_solver("narma10", alphas=(0, 0.01, 0.1, 1, 10, 100)),
    n_runs=10,
)
print(results["test_nrmse"], results["test_nrmse_std"])
```
The same is available from the command line, saving results to `results/`:
```
python -m scripts.evaluate narma10 --hparams configs/hparams/narma10.yaml
```
The notebooks in `notebooks/` run this evaluation over all benchmarks of a task class
and summarize the results in a table. They read the hyperparameters of each benchmark
from `configs/hparams/<dataset>.yaml`, falling back to `configs/hparams/example.yaml`.

## Model selection
Model selection runs as a [Weights & Biases](https://wandb.ai) sweep (Bayesian search by
default), where every configuration is evaluated as above and the validation metric is
optimized. To use your own account:
1. authenticate once with `wandb login` (or export `WANDB_API_KEY`);
2. set your username or team as `entity` in [`configs/wandb.yaml`](configs/wandb.yaml)
   (or export `WANDB_ENTITY`). Each benchmark logs to the project
   `<project_prefix>-<dataset>`, e.g. `paralesn-narma10`.

Then launch a sweep (run the same command with `--sweep-id <id>` to add agents in
parallel or to resume it):
```
python -m scripts.tune narma10 --sweep configs/sweeps/paralesn.yaml --count 500
python -m scripts.tune narma10 --sweep configs/sweeps/paralesn_deep.yaml --count 500
```
To evaluate the best configuration found, copy its hyperparameters and selected `reg`
from the Weights & Biases project into a YAML file and run, e.g.:
```
python -m scripts.evaluate narma10 --hparams configs/hparams/narma10.yaml --log-carbon
python -m scripts.evaluate forda --hparams <file> --fit-on trainval --log-carbon
```
`--log-carbon` additionally measures duration, energy and emissions with
[CodeCarbon](https://codecarbon.io).

## Citation
If you use the model or code in this repository, consider citing our paper:
```
@inproceedings{pinna2026paralesn,
  title={ParalESN: Enabling parallel information processing in Reservoir Computing},
  author={Pinna, Matteo and Lagomarsini, Giacomo and Ceni, Andrea and Gallicchio, Claudio},
  booktitle={International Conference on Machine Learning},
  year={2026},
  organization={PMLR}
}
```

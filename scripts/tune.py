"""Run model selection of ParalESN on a benchmark with a Weights & Biases sweep.

The entity and project naming come from configs/wandb.yaml (or the environment
variables WANDB_ENTITY and WANDB_PROJECT_PREFIX). Authenticate first with
`wandb login`.

Usage
-----
python -m scripts.tune narma10 --sweep configs/sweeps/paralesn.yaml --count 500
python -m scripts.tune forda --sweep configs/sweeps/paralesn_deep.yaml --device cuda
python -m scripts.tune narma10 --sweep configs/sweeps/paralesn.yaml --sweep-id <id>
"""

import argparse

from src.data import DATASETS, load_dataset
from src.training import make_solver
from src.tuning import Tuner, WandbConfig, load_sweep


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", choices=sorted(DATASETS))
    parser.add_argument("--sweep", required=True, help="YAML search space.")
    parser.add_argument("--count", type=int, help="Number of configurations.")
    parser.add_argument("--sweep-id", help="Resume (or join) an existing sweep.")
    parser.add_argument("--wandb-config", help="Alternative to configs/wandb.yaml.")
    parser.add_argument("--n-units", type=int, help="Default: as in the paper.")
    parser.add_argument("--n-runs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--log-carbon", action="store_true")
    parser.add_argument("--thread-limit", type=int)
    parser.add_argument("--root", default="data", help="Root directory of the data.")
    args = parser.parse_args()

    sweep, alphas = load_sweep(args.sweep)
    solver = make_solver(
        args.dataset, alphas=alphas, device=args.device, batch_size=args.batch_size
    )
    tuner = Tuner(
        data=load_dataset(args.dataset, root=args.root),
        solver=solver,
        wandb_config=WandbConfig.load(args.wandb_config),
        fixed_hparams={"n_units": args.n_units or DATASETS[args.dataset].n_units},
        n_runs=args.n_runs,
        seed=args.seed,
        log_carbon=args.log_carbon,
        thread_limit=args.thread_limit,
    )
    sweep_id = tuner.run(sweep, count=args.count, sweep_id=args.sweep_id)
    print(f"Sweep {sweep_id} done; results in project `{tuner.project}`.")


if __name__ == "__main__":
    main()

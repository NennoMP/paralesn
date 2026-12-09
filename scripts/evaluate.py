"""Evaluate a ParalESN configuration on a benchmark over multiple initializations.

The hyperparameters come either from a YAML file or from the best run of a Weights &
Biases project. If they include the readout regularization `reg`, only that value is
used; otherwise the best of `--alphas` on the validation split is selected. Results
and the resolved configuration are saved as JSON.

Usage
-----
python -m scripts.evaluate narma10 --hparams configs/hparams/example.yaml
python -m scripts.evaluate forda --from-wandb --fit-on trainval --log-carbon
"""

import argparse
import json
from pathlib import Path

import yaml

from src.data import DATASETS, load_dataset
from src.training import HIGHER_IS_BETTER, evaluate, make_solver
from src.tuning import WandbConfig, fetch_best_hparams


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", choices=sorted(DATASETS))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--hparams", help="YAML file with the hyperparameters.")
    source.add_argument(
        "--from-wandb",
        action="store_true",
        help="Use the best run of the benchmark's project (see configs/wandb.yaml).",
    )
    parser.add_argument("--sweep-id", help="With --from-wandb, restrict to a sweep.")
    parser.add_argument("--wandb-config", help="Alternative to configs/wandb.yaml.")
    parser.add_argument("--n-units", type=int, help="Default: as in the paper.")
    parser.add_argument(
        "--alphas", type=float, nargs="+", default=[0, 0.01, 0.1, 1, 10, 100]
    )
    parser.add_argument(
        "--fit-on",
        choices=["train", "trainval"],
        default="train",
        help="Classification only: fit the readout on train or train+validation "
        "(the latter requires a fixed `reg`).",
    )
    parser.add_argument("--n-runs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--log-carbon", action="store_true")
    parser.add_argument("--thread-limit", type=int)
    parser.add_argument("--root", default="data", help="Root directory of the data.")
    parser.add_argument("--output", default="results", help="Output directory.")
    args = parser.parse_args()

    spec = DATASETS[args.dataset]
    if args.hparams:
        hparams = yaml.safe_load(Path(args.hparams).read_text())
    else:
        wandb_config = WandbConfig.load(args.wandb_config)
        metric = spec.metrics[0]
        hparams = fetch_best_hparams(
            project=wandb_config.project(args.dataset),
            metric=f"val_{metric}",
            higher_is_better=metric in HIGHER_IS_BETTER,
            entity=wandb_config.entity,
            sweep_id=args.sweep_id,
        )
    hparams["n_units"] = args.n_units or hparams.get("n_units") or spec.n_units
    alphas = args.alphas if hparams.get("reg") is None else [hparams["reg"]]

    solver_kwargs = {"batch_size": args.batch_size}
    if spec.kind == "classification":
        solver_kwargs["fit_on"] = args.fit_on
    solver = make_solver(
        args.dataset, alphas=tuple(alphas), device=args.device, **solver_kwargs
    )

    summary = evaluate(
        hparams,
        load_dataset(args.dataset, root=args.root),
        solver,
        n_runs=args.n_runs,
        seed=args.seed,
        log_carbon=args.log_carbon,
        thread_limit=args.thread_limit,
    )
    print(json.dumps(summary, indent=2))

    output = Path(args.output) / f"{args.dataset}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {"args": vars(args), "hparams": hparams, "results": summary}, indent=2
        )
    )
    print(f"Results saved to {output}.")


if __name__ == "__main__":
    main()

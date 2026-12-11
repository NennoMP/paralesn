"""Evaluate a ParalESN configuration on a benchmark over multiple initializations.

The hyperparameters are read from a YAML file. If they include the readout
regularization `reg`, only that value is used; otherwise the best of the paper's grid
is selected on the validation split. Results and the resolved configuration are saved
as JSON.

Usage
-----
python -m scripts.evaluate narma10 --hparams configs/hparams/narma10.yaml
python -m scripts.evaluate forda --hparams <file> --fit-on trainval --log-carbon
"""

import argparse
import json
from pathlib import Path

import yaml

from src.data import DATASETS, load_dataset
from src.training import evaluate, make_solver

# regularization strengths of the readout explored in the paper
ALPHAS = (0, 0.01, 0.1, 1, 10, 100)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", choices=sorted(DATASETS))
    parser.add_argument("--hparams", required=True, help="YAML hyperparameters.")
    parser.add_argument("--n-runs", type=int, default=10)
    parser.add_argument(
        "--fit-on",
        choices=["train", "trainval"],
        default="train",
        help="Classification only: fit the readout on train or train+validation "
        "(the latter requires a fixed `reg`).",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--log-carbon", action="store_true")
    parser.add_argument("--output", default="results", help="Output directory.")
    args = parser.parse_args()

    spec = DATASETS[args.dataset]
    hparams = yaml.safe_load(Path(args.hparams).read_text())
    hparams.setdefault("n_units", spec.n_units)
    alphas = ALPHAS if hparams.get("reg") is None else (hparams["reg"],)

    solver_kwargs = {"batch_size": args.batch_size}
    if spec.kind == "classification":
        solver_kwargs["fit_on"] = args.fit_on
    solver = make_solver(
        args.dataset, alphas=alphas, device=args.device, **solver_kwargs
    )

    summary = evaluate(
        hparams,
        load_dataset(args.dataset),
        solver,
        n_runs=args.n_runs,
        log_carbon=args.log_carbon,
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

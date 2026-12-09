"""Generate the synthetic benchmarks and download the real-world ones.

Usage
-----
python -m scripts.prepare_data                       # every benchmark
python -m scripts.prepare_data narma10 etth1 forda   # selected benchmarks
"""

import argparse

from src.data import DATASETS, load_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "datasets",
        nargs="*",
        default=sorted(DATASETS),
        choices=sorted(DATASETS),
        metavar="DATASET",
        help="Benchmarks to prepare (default: all).",
    )
    parser.add_argument("--root", default="data", help="Root directory of the data.")
    args = parser.parse_args()

    for name in args.datasets:
        data = load_dataset(name, root=args.root)
        print(f"[{name}] ready ({type(data).__name__}, in_size={data.in_size}).")


if __name__ == "__main__":
    main()

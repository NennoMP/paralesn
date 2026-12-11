"""Generate and download the benchmarks not shipped with the repository.

The Lorenz96 and memory capacity series are generated, and the UCR/UEA datasets
downloaded, into `data/`; the other benchmarks are only checked to load.

Usage
-----
python -m scripts.prepare_data                        # every benchmark
python -m scripts.prepare_data lorenz25 memcap forda  # selected benchmarks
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
    args = parser.parse_args()

    for name in args.datasets:
        data = load_dataset(name)
        print(f"[{name}] ready ({type(data).__name__}, in_size={data.in_size}).")


if __name__ == "__main__":
    main()

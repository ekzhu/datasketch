"""
Benchmarking the throughput of MinHash.update_batch per permutation scheme.

All schemes sketch the same tokens with the same seed and num_perm on the
CPU. Each result is checked against repeated update() calls of its own scheme.
The default run needs a few seconds and no download.
"""

import argparse
import platform
import statistics
import time

import numpy as np

import datasketch
from datasketch import MinHash

SCHEMES = ("legacy", "affine32", "affine64")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def tokens_per_second(tokens, scheme, num_perm, seed, repeats):
    """Return the median throughput of `repeats` runs of update_batch."""
    expected = MinHash(num_perm=num_perm, seed=seed, scheme=scheme)
    for token in tokens:
        expected.update(token)
    rates = []
    for _ in range(repeats):
        m = MinHash(num_perm=num_perm, seed=seed, scheme=scheme)
        start = time.perf_counter()
        m.update_batch(tokens)
        rates.append(len(tokens) / (time.perf_counter() - start))
        if not np.array_equal(m.hashvalues, expected.hashvalues):
            raise RuntimeError(f"update_batch differs from update for {scheme}")
    return statistics.median(rates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=positive_int, default=50_000)
    parser.add_argument("--num-perm", type=positive_int, nargs="+", default=[128, 256])
    parser.add_argument("--repeats", type=positive_int, default=7)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    print(
        f"datasketch {datasketch.__version__}, NumPy {np.__version__}, "
        f"Python {platform.python_version()}, {platform.system()} {platform.machine()}"
    )
    print(f"{args.tokens} tokens, seed {args.seed}, median of {args.repeats} runs")
    tokens = [b"token-%d" % i for i in range(args.tokens)]
    for num_perm in args.num_perm:
        for scheme in SCHEMES:
            rate = tokens_per_second(tokens, scheme, num_perm, args.seed, args.repeats)
            print(f"num_perm={num_perm:<5} {scheme:<9} {rate:>12,.0f} tokens/s")


if __name__ == "__main__":
    main()

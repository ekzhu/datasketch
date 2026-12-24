"""Run each planner in a separate process for independent peak RSS (Linux)."""

import argparse
import resource
import time

import numpy as np

from datasketch.lshensemble_partition import _compute_best_partitions, _compute_nfps_real, optimal_partitions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense", action="store_true", help="Run the quadratic-memory baseline")
    parser.add_argument("--sizes", type=int, default=1024)
    parser.add_argument("--parts", type=int, default=16)
    args = parser.parse_args()
    sizes = np.arange(1, args.sizes + 1)
    counts = np.ones_like(sizes)
    start = time.perf_counter()
    if args.dense:
        bounds, _, _ = _compute_best_partitions(args.parts, sizes, _compute_nfps_real(counts, sizes))
    else:
        bounds = optimal_partitions(sizes, counts, args.parts)
    elapsed = time.perf_counter() - start
    print(f"{elapsed:.3f} s, peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.1f} MiB")
    print("Upper bounds:", [int(high) for _, high in bounds])


if __name__ == "__main__":
    main()

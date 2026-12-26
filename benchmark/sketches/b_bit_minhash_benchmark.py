"""
Benchmarking the accuracy of b-bit MinHash against the full MinHash.

For each true Jaccard similarity, two sets with exactly that similarity
are sketched 100 times, each run using a different set of random hash
functions (a different MinHash seed). The plot shows the sorted Jaccard
estimates of all runs for LeanMinHash and for 1-, 2- and 3-bit MinHash
against the exact similarity, so the vertical span of each line is the
spread of the estimator; the standard deviation of each estimator is
printed in each panel. LeanMinHash keeps the full hash values, so its
estimates are those of the MinHash it was made from.

The legend shows two sizes of each sketch: the serialized bytes from
`bytesize()` and the bytes of the `hashvalues` array in memory.
"""

import logging

import numpy as np

from datasketch.minhash import MinHash
from datasketch.b_bit_minhash import bBitMinHash
from datasketch.lean_minhash import LeanMinHash

# Produce some bytes
int_bytes = lambda x: ("a-%d-%d" % (x, x)).encode("utf-8")


def make_sets(jaccard, union_size):
    """Two lists of distinct tokens whose union has `union_size` tokens."""
    num_common = int(round(jaccard * union_size))
    num_a_only = (union_size - num_common + 1) // 2
    tokens = [int_bytes(i) for i in range(union_size)]
    common = tokens[:num_common]
    a_only = tokens[num_common : num_common + num_a_only]
    b_only = tokens[num_common + num_a_only :]
    return common + a_only, common + b_only


def exact_jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


def sketch_sizes(num_perm, bits):
    """Serialized bytes and array bytes of LeanMinHash and each b-bit MinHash."""
    m = MinHash(num_perm=num_perm)
    sketches = {"lean": LeanMinHash(m)}
    for b in bits:
        sketches[b] = bBitMinHash(m, b)
    return {key: (sketch.bytesize(), sketch.hashvalues.nbytes) for key, sketch in sketches.items()}


def run(a, b_set, num_perm, num_runs, bits):
    estimates = {"lean": []}
    for b in bits:
        estimates[b] = []
    for seed in range(1, num_runs + 1):
        m1 = MinHash(num_perm=num_perm, seed=seed)
        m2 = MinHash(num_perm=num_perm, seed=seed)
        m1.update_batch(a)
        m2.update_batch(b_set)
        estimates["lean"].append(LeanMinHash(m1).jaccard(LeanMinHash(m2)))
        for b in bits:
            estimates[b].append(bBitMinHash(m1, b).jaccard(bBitMinHash(m2, b)))
    return estimates


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    logging.basicConfig(level=logging.INFO)

    num_perm = 128
    num_runs = 100
    union_size = 5000
    jaccards = [0.2, 0.4, 0.8]
    bits = [1, 2, 3]
    output = "b_bit_minhash_benchmark.png"

    labels = {"lean": "LeanMinHash"}
    for b in bits:
        labels[b] = "%d-bit" % b
    sizes = sketch_sizes(num_perm, bits)
    for key, (serialized, array) in sizes.items():
        logging.info("%s: %d bytes serialized, %d bytes in the array" % (labels[key], serialized, array))

    fig, axes = plt.subplots(1, len(jaccards), sharex=True, sharey=True, figsize=(15, 4.5))
    runs = range(1, num_runs + 1)
    for ax, jaccard in zip(axes, jaccards):
        a, b_set = make_sets(jaccard, union_size)
        exact = exact_jaccard(a, b_set)
        logging.info("> Running with exact Jaccard %.4g" % exact)
        estimates = run(a, b_set, num_perm, num_runs, bits)
        # Sort each estimator's runs so the slope and vertical span of a line
        # show the spread of that estimator directly.
        for key, values in estimates.items():
            ax.plot(runs, sorted(values), label="%s: %d / %d" % (labels[key], *sizes[key]))
        ax.axhline(exact, color="black", linestyle="--", label="Exact")
        # Print the standard deviation of each estimator, in the corner
        # away from the curves.
        y0 = 0.29 if exact >= 0.6 else 0.96
        ax.text(0.03, y0, "std of estimates", transform=ax.transAxes, fontsize=9, va="top")
        for i, (key, values) in enumerate(estimates.items()):
            ax.text(
                0.03,
                y0 - 0.055 * (i + 1),
                "%s: %.3f" % (labels[key], np.std(values)),
                transform=ax.transAxes,
                fontsize=9,
                color="C%d" % i,
                va="top",
            )
        ax.set_title("%d perm funcs, exact = %.4g" % (num_perm, exact))
        ax.set_xlabel("Runs with random hash functions, sorted by estimate")
        ax.set_ylim(0.0, 1.0)
        ax.grid()
    axes[0].set_ylabel("Jaccard")
    axes[-1].legend(loc="lower right", title="bytes: serialized / array")

    plt.tight_layout()
    fig.savefig(output)
    logging.info("Plot saved to %s" % output)


if __name__ == "__main__":
    main()

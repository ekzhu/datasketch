import itertools

import numpy as np
import pytest

from datasketch.lshensemble_partition import (
    _compute_best_partitions,
    _compute_nfps_real,
    optimal_partitions,
)


def _partition_nfps(partitions, sizes, nfps):
    index = {size: i for i, size in enumerate(sizes)}
    return sum(nfps[index[lower], index[upper]] for lower, upper in partitions)


def _brute_force_nfps(num_part, sizes, nfps):
    n = len(sizes)
    best = float("inf")
    for cuts in itertools.combinations(range(n - 1), num_part - 1):
        lowers = (0, *(c + 1 for c in cuts))
        uppers = (*cuts, n - 1)
        best = min(best, sum(nfps[l, u] for l, u in zip(lowers, uppers)))
    return best


@pytest.mark.parametrize("num_part", [3, 4, 5, 6])
def test_optimal_partitions_minimize_expected_false_positives(num_part):
    sizes = np.array([1, 2, 3, 5, 8, 13, 21, 34, 55])
    counts = np.array([90, 40, 25, 12, 30, 6, 4, 9, 2])
    nfps = _compute_nfps_real(counts, sizes)

    partitions = optimal_partitions(sizes, counts, num_part)
    _, total_nfps, _ = _compute_best_partitions(num_part, sizes, nfps)

    assert len(partitions) == num_part
    assert partitions[0][0] == sizes[0]
    assert partitions[-1][1] == sizes[-1]
    for (_, upper), (lower, _) in itertools.pairwise(partitions):
        assert np.searchsorted(sizes, lower) == np.searchsorted(sizes, upper) + 1
    expected = _brute_force_nfps(num_part, sizes, nfps)
    assert _partition_nfps(partitions, sizes, nfps) == pytest.approx(expected)
    assert total_nfps == pytest.approx(expected)


def test_small_distributions_against_dense_planner():
    sizes = np.array([1, 2, 4, 7, 13])
    for frequencies in itertools.product([1, 1000], repeat=len(sizes)):
        counts = np.array(frequencies)
        nfps = _compute_nfps_real(counts, sizes)
        for parts in range(2, len(sizes)):
            actual = optimal_partitions(sizes, counts, parts)
            baseline, _, _ = _compute_best_partitions(parts, sizes, nfps)
            assert actual == baseline
            assert _partition_nfps(actual, sizes, nfps) == pytest.approx(_brute_force_nfps(parts, sizes, nfps))


def test_large_products_and_adjacent_sizes():
    base = 2**62
    sizes = np.array([base, base + 1, base + 5])
    counts = np.array([3, 2, 1])
    assert optimal_partitions(sizes, counts, 2) == [(base, base + 1), (base + 5, base + 5)]


def test_planner_does_not_build_dense_costs(monkeypatch):
    def unexpected(*args):
        pytest.fail("dense interval matrix requested")

    monkeypatch.setattr("datasketch.lshensemble_partition._compute_nfps_real", unexpected)
    sizes = np.arange(1, 1025)
    assert len(optimal_partitions(sizes, np.ones_like(sizes), 4)) == 4


def test_rounding_in_multistage_tie():
    sizes = np.array([1, 3, 5, 11, 14, 15, 24, 26])
    counts = np.array([2, 5, 5, 5, 3, 3, 5, 7])
    baseline, _, _ = _compute_best_partitions(5, sizes, _compute_nfps_real(counts, sizes))
    assert optimal_partitions(sizes, counts, 5) == baseline

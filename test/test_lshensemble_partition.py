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
    for (_, upper), (lower, _) in zip(partitions, partitions[1:]):
        assert np.searchsorted(sizes, lower) == np.searchsorted(sizes, upper) + 1
    expected = _brute_force_nfps(num_part, sizes, nfps)
    assert _partition_nfps(partitions, sizes, nfps) == pytest.approx(expected)
    assert total_nfps == pytest.approx(expected)

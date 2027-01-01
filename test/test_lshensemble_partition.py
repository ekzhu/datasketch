import itertools

import numpy as np
import pytest

from datasketch.lshensemble_partition import (
    _compute_best_partitions,
    _compute_nfp_real,
    _compute_nfp_uniform,
    _compute_nfps_real,
    _compute_nfps_uniform,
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


def test_compute_nfps_matrices_match_scalar_definitions():
    rng = np.random.RandomState(123)
    sizes = np.array([1, 3, 7, 12, 25, 50, 100], dtype=np.int64)
    counts = rng.randint(0, 50, size=len(sizes), dtype=np.int64)
    cum_counts = np.cumsum(counts)

    nfps_u = _compute_nfps_uniform(cum_counts, sizes)
    nfps_r = _compute_nfps_real(counts, sizes)
    n = len(sizes)
    for l in range(n):
        assert nfps_u[l, :l].tolist() == [0.0] * l
        assert nfps_r[l, :l].tolist() == [0.0] * l
        for u in range(l, n):
            assert nfps_u[l, u] == pytest.approx(_compute_nfp_uniform(l, u, cum_counts, sizes))
            assert nfps_r[l, u] == pytest.approx(_compute_nfp_real(l, u, counts, sizes))

    # Empty inputs and single-element inputs.
    assert _compute_nfps_uniform(np.array([]), np.array([])).shape == (0, 0)
    assert _compute_nfps_real(np.array([]), np.array([])).shape == (0, 0)
    assert _compute_nfps_uniform(np.array([5]), np.array([10])).tolist() == [[0.0]]
    assert _compute_nfps_real(np.array([5]), np.array([10])).tolist() == [[0.0]]

    # Overflowing products (> int64 max) still match the scalar formula.
    big_counts = np.array([10**15, 2 * 10**15, 3 * 10**15], dtype=np.int64)
    big_sizes = np.array([10**6, 2 * 10**6, 3 * 10**6], dtype=np.int64)
    big_cum = np.cumsum(big_counts)
    big_r = _compute_nfps_real(big_counts, big_sizes)
    big_u = _compute_nfps_uniform(big_cum, big_sizes)
    for l in range(3):
        for u in range(l, 3):
            assert big_r[l, u] == pytest.approx(_compute_nfp_real(l, u, big_counts, big_sizes))
            assert big_u[l, u] == pytest.approx(_compute_nfp_uniform(l, u, big_cum, big_sizes))

    # Multi-block inputs (> _NFP_BLOCK_SIZE=64) match scalar formulas across block boundaries.
    m_sizes = np.arange(1, 145, dtype=np.int64)
    m_counts = np.random.RandomState(7).randint(1, 50, size=len(m_sizes), dtype=np.int64)
    m_cum = np.cumsum(m_counts)
    m_r = _compute_nfps_real(m_counts, m_sizes)
    m_u = _compute_nfps_uniform(m_cum, m_sizes)
    for l in (0, 1, 63, 64, 65, 127, 128, 143):
        assert m_r[l, :l].tolist() == [0.0] * l
        assert m_u[l, :l].tolist() == [0.0] * l
        for u in (l, 63, 64, 65, 128, 143):
            if u >= l:
                assert m_r[l, u] == pytest.approx(_compute_nfp_real(l, u, m_counts, m_sizes))
                assert m_u[l, u] == pytest.approx(_compute_nfp_uniform(l, u, m_cum, m_sizes))

    # Blocked path in _compute_nfps_uniform (> _UNIFORM_DENSE_LIMIT=512) matches dense formula.
    large_n = 530
    l_sizes = np.arange(1, large_n + 1, dtype=np.int64)
    l_cum = np.cumsum(np.arange(1, large_n + 1, dtype=np.int64))
    l_u = _compute_nfps_uniform(l_cum, l_sizes)
    cc_prev = np.concatenate(([0], l_cum[:-1]))
    expected_u = np.triu(
        (l_cum[None, :] - cc_prev[:, None])
        * (l_sizes[None, :] - l_sizes[:, None])
        / (2.0 * l_sizes[None, :])
    )
    assert np.allclose(l_u, expected_u, rtol=1e-13, atol=1e-12)
    assert np.array_equal(np.tril(l_u, -1), np.zeros((large_n, large_n)))


def test_optimal_partitions_multi_block_and_large_domain_match_dense_planner():
    rng = np.random.RandomState(99)
    # 160 sizes spans multiple _DP_BLOCK_SIZE=64 blocks.
    sizes = np.arange(1, 161, dtype=np.int64)
    counts = rng.randint(1, 200, size=len(sizes), dtype=np.int64)
    nfps = _compute_nfps_real(counts, sizes)
    assert optimal_partitions(sizes, counts, 1) == [(sizes[0], sizes[-1])]
    for num_part in (2, 3, 8, 16):
        actual = optimal_partitions(sizes, counts, num_part)
        baseline, _, _ = _compute_best_partitions(num_part, sizes, nfps)
        assert actual == baseline

    # Sizes <= 2**53 whose product with total count exceeds int64 max (object dtype path).
    med_sizes = np.array([1, 10, 100, 10**6, 10**7, 10**8], dtype=np.int64)
    med_counts = np.array([10**8, 10**8, 10**8, 10**8, 10**8, 10**8], dtype=np.int64)
    med_nfps = _compute_nfps_real(med_counts, med_sizes)
    assert optimal_partitions(med_sizes, med_counts, 3) == _compute_best_partitions(3, med_sizes, med_nfps)[0]


"""Create optimal partition intervals for LSH Ensemble.

    [l1, u1], [l2, u2], ...

with all boundaries inclusive, using set size distribution.
"""

import numpy as np

# Row-block widths chosen so intermediate buffers stay resident in L2 cache.
_DP_BLOCK_SIZE = 32
_NFP_BLOCK_SIZE = 64
_UNIFORM_DENSE_LIMIT = 512


def _shifted_prefix(arr: np.ndarray) -> np.ndarray:
    """Return an array with out[0] = 0 and out[i] = arr[i - 1] for i >= 1."""
    prev = np.empty_like(arr)
    prev[0] = 0
    prev[1:] = arr[:-1]
    return prev


def _compute_nfp_uniform(l, u, cum_counts, sizes):
    """Computes the expected number of false positives caused by using
    u to approximate set sizes in the interval [l, u], assuming uniform
    distribution of set sizes within the interval.

    Args:
        l: the lower bound on set sizes.
        u: the upper bound on set sizes.
        cum_counts: the complete cumulative distribution of set sizes.
        sizes: the complete domain of set sizes.

    Return (float): the expected number of false positives.

    """
    if l > u:
        raise ValueError("l must be less or equal to u")
    n = cum_counts[u] if l == 0 else cum_counts[u] - cum_counts[l - 1]
    return n * float(sizes[u] - sizes[l]) / float(2 * sizes[u])


def _compute_nfps_uniform(cum_counts, sizes):
    """Computes the matrix of expected false positives for all possible
    sub-intervals of the complete domain of set sizes, assuming uniform
    distribution of set_sizes within each sub-intervals.

    Args:
        cum_counts: the complete cumulative distribution of set sizes.
        sizes: the complete domain of set sizes.

    Return (np.array): the 2-D array of expected number of false positives
        for every pair of [l, u] interval, where l is axis-0 and u is
        axis-1.

    """
    cc = np.asarray(cum_counts)
    s = np.asarray(sizes)
    n = len(s)
    nfps = np.zeros((n, n), dtype=np.float64)
    if n == 0:
        return nfps
    cc_prev = _shifted_prefix(cc)
    s_f = s.astype(np.float64)
    if n <= _UNIFORM_DENSE_LIMIT:
        n_mat = (cc[None, :] - cc_prev[:, None]).astype(np.float64)
        return np.triu(n_mat * (s_f[None, :] - s_f[:, None]) / (2.0 * s_f[None, :]))

    inv_2u = 0.5 / s_f
    for ub in range(0, n, _NFP_BLOCK_SIZE):
        ue = min(ub + _NFP_BLOCK_SIZE, n)
        blen = ue - ub
        n_mat = (cc[ub:ue, None] - cc_prev[None, :ue]).astype(np.float64)
        n_mat *= s_f[ub:ue, None] - s_f[None, :ue]
        n_mat *= inv_2u[ub:ue, None]
        for jj in range(blen):
            n_mat[jj, ub + jj + 1 :] = 0.0
        nfps[:ue, ub:ue] = n_mat.T
    return nfps


def _compute_nfp_real(l, u, counts, sizes):
    """Computes the expected number of false positives caused by using
    u to approximate set sizes in the interval [l, u], using the real
    set size distribution.

    Args:
        l: the lower bound on set sizes.
        u: the upper bound on set sizes.
        counts: the complete distribution of set sizes.
        sizes: the complete domain of set sizes.

    Return (float): the expected number of false positives.

    """
    if l > u:
        raise ValueError("l must be less or equal to u")
    return np.sum((float(sizes[u]) - sizes[l : u + 1]) / float(sizes[u]) * counts[l : u + 1])


def _compute_nfps_real(counts, sizes, _block_size: int = _NFP_BLOCK_SIZE):
    """Computes the matrix of expected false positives for all possible
    sub-intervals of the complete domain of set sizes.

    Args:
        counts: the complete distribution of set sizes.
        sizes: the complete domain of set sizes.

    Return (np.array): the 2-D array of expected number of false positives
        for every pair of [l, u] interval, where l is axis-0 and u is
        axis-1.

    """
    counts_arr = np.asarray(counts)
    sizes_arr = np.asarray(sizes)
    n = len(sizes_arr)
    nfps = np.zeros((n, n), dtype=np.float64)
    if n == 0:
        return nfps
    is_int = np.issubdtype(counts_arr.dtype, np.integer) and np.issubdtype(sizes_arr.dtype, np.integer)
    if is_int:
        total = sum(map(int, counts_arr))
        use_int64 = int(sizes_arr[-1]) * total <= np.iinfo(np.int64).max
        dtype = np.int64 if use_int64 else object
    else:
        dtype = np.float64
    c = np.asarray(counts_arr, dtype=dtype)
    s_f = np.asarray(sizes_arr, dtype=np.float64)

    for ub in range(0, n, _block_size):
        ue = min(ub + _block_size, n)
        blen = ue - ub
        uppers = s_f[ub:ue, None]

        # Diagonal block [ub:ue, ub:ue]: compute suffix sums for l in [ub, u].
        s_blk = s_f[ub:ue][::-1]
        c_blk = c[ub:ue][::-1]
        terms = ((uppers - s_blk[None, :]) / uppers) * c_blk[None, :]
        r_idx = np.arange(blen)[None, :]
        min_r = (blen - 1) - np.arange(blen)[:, None]
        terms = np.where(r_idx < min_r, 0.0, terms)
        if terms.dtype == np.float64:
            np.cumsum(terms, axis=1, out=terms)
            blk = terms[:, ::-1]
        else:
            blk = np.cumsum(terms, axis=1)[:, ::-1]
        il = np.tril_indices(blen)
        nfps[ub + il[1], ub + il[0]] = blk[il]

        # Rows [0:ub] equal sum_{k=l}^{ub-1} + sum_{k=ub}^{u}.
        if ub > 0:
            s_above = s_f[:ub][::-1]
            c_above = c[:ub][::-1]
            terms_above = ((uppers - s_above[None, :]) / uppers) * c_above[None, :]
            if terms_above.dtype == np.float64:
                np.cumsum(terms_above, axis=1, out=terms_above)
                above = terms_above[:, ::-1]
            else:
                above = np.cumsum(terms_above, axis=1)[:, ::-1]
            nfps[:ub, ub:ue] = above.T + blk[:, 0][None, :]

    return nfps


def _compute_best_partitions(num_part, sizes, nfps):
    """Computes the optimal partitions given the size distributions
    and computed number of expected false positives for all sub-intervals.

    Args:
        num_part (int): The number of partitions to create.
        sizes (numpy.array): The complete domain of set sizes in sorted order.
        nfps (numpy.array): The computed number of expected false positives
            for all sub-intervals; axis-0 is for the indexes of lower bounds and
            axis-1 is for the indexes of upper bounds.

    Returns:
        partitions (list): list of lower and upper bounds of set sizes for
            all partitions.
        total_nfps (float): total number of expected false positives from all
            partitions.
        cost (numpy.array): a N x p-1 matrix of the computed optimal NFPs for
            all sub-problems given upper bound set size and number of partitions.

    """
    n = len(sizes)
    if num_part < 2:
        raise ValueError("num_part cannot be less than 2")
    if num_part > n:
        raise ValueError("num_part cannot be greater than the domain size of all set sizes")

    # If number of partitions is 2, then simply find the upper bound
    # of the first partition.
    if num_part == 2:
        totals = nfps[0, :-1] + nfps[1:, n - 1]
        u = int(np.argmin(totals))
        return (
            [
                (sizes[0], sizes[u]),
                (sizes[u + 1], sizes[-1]),
            ],
            float(totals[u]),
            None,
        )

    # Initialize subproblem total NFPs.
    cost = np.zeros((n, num_part - 2))

    # Compute p >= 2 until before p = num_part with vectorized transitions.
    m2 = n - 1
    mask2 = np.triu(np.ones((m2, m2), dtype=bool))
    cost[1:, 0] = np.min(np.where(mask2, nfps[0, :-1][:, None] + nfps[1:, 1:], np.inf), axis=0)

    for p in range(3, num_part):
        m = n - p + 1
        mask = np.triu(np.ones((m, m), dtype=bool))
        cand = np.where(mask, cost[p - 2 : n - 1, p - 3][:, None] + nfps[p - 1:, p - 1:], np.inf)
        cost[p - 1:, p - 2] = np.min(cand, axis=0)

    p = num_part
    last_costs = cost[p - 2 : n - 1, p - 3] + nfps[p - 1:, n - 1]
    u = int(np.argmin(last_costs)) + (p - 2)
    total_nfps = float(last_costs[u - (p - 2)])
    partitions = [
        (sizes[u + 1], sizes[-1]),
    ]
    p -= 1
    # Back track to find the best partitions.
    while p > 1:
        if p == 2:
            u1_best = int(np.argmin(nfps[0, :u] + nfps[1 : u + 1, u]))
        else:
            u1_best = int(np.argmin(cost[p - 2 : u, p - 3] + nfps[p - 1 : u + 1, u])) + (p - 2)
        partitions.insert(0, (sizes[u1_best + 1], sizes[u]))
        u = u1_best
        p -= 1
    partitions.insert(0, (sizes[0], sizes[u]))
    return [partitions, total_nfps, cost]


def optimal_partitions(sizes, counts, num_part):
    """Compute the optimal partitions given a distribution of set sizes.

    Args:
        sizes (numpy.array): The complete domain of set sizes in ascending
            order.
        counts (numpy.array): The frequencies of all set sizes in the same
            order as `sizes`.
        num_part (int): The number of partitions to create.

    Returns:
        list: A list of partitions in the form of `(lower, upper)` tuples,
            where `lower` and `upper` are lower and upper bound (inclusive)
            set sizes of each partition.

    """
    if num_part < 2:
        return [(sizes[0], sizes[-1])]
    if num_part >= len(sizes):
        return [(x, x) for x in sizes]  # partitions

    n = len(sizes)
    # Column j in row p covers the first p+j sizes, leaving at least
    # one size for every remaining partition.
    width = n - num_part + 1
    splits = np.empty((num_part - 1, width), dtype=np.intp)

    # Bound all products before multiplying. Python integers also preserve
    # small differences between adjacent sizes above float64 precision.
    total = sum(map(int, counts))
    use_int64 = int(sizes[-1]) * total <= np.iinfo(np.int64).max
    dtype = np.int64 if use_int64 else object
    weights = np.asarray(counts, dtype=dtype)
    domain = np.asarray(sizes, dtype=dtype)
    freq = np.cumsum(weights)
    mass = np.cumsum(domain * weights)

    def boundaries(p_cur, j_cur):
        while p_cur > 1:
            i = splits[p_cur - 2, j_cur]
            yield p_cur - 1 + i, p_cur - 1 + j_cur
            j_cur = i
            p_cur -= 1
        yield 0, j_cur

    def historical_cost(p_cur, j_cur, i):
        # Repeat the original summation order for paths within a few rounding units.
        end_idx = p_cur - 1 + j_cur
        intervals = list(boundaries(p_cur - 1, i))
        cost = sum(_compute_nfp_real(a, b, counts, sizes) for a, b in reversed(intervals))
        return cost + _compute_nfp_real(p_cur - 1 + i, end_idx, counts, sizes)

    previous = np.asarray((domain[:width] * freq[:width] - mass[:width]) / domain[:width], dtype=float)
    if use_int64 and int(domain[-1]) * total <= 2**53:
        domain_f = domain.astype(np.float64)
        freq_f = freq.astype(np.float64)
        mass_f = mass.astype(np.float64)
        current = np.empty(width, dtype=np.float64)
        buf1 = np.empty((_DP_BLOCK_SIZE, width), dtype=np.float64)
        buf2 = np.empty((_DP_BLOCK_SIZE, width), dtype=np.float64)
        rows = np.arange(_DP_BLOCK_SIZE)
        for p in range(2, num_part + 1):
            if p == num_part:
                upper = domain[-1]
                numerator = upper * (freq[-1] - freq[p - 2 : n - 1]) - (mass[-1] - mass[p - 2 : n - 1])
                costs = previous + numerator / upper
                best = int(np.argmin(costs))
                limit = costs[best] + 8 * np.spacing(costs[best])
                tied = np.flatnonzero(costs <= limit)
                if len(tied) > 1:
                    best = int(min(tied, key=lambda i, p_cur=p: historical_cost(p_cur, width - 1, int(i))))
                splits[p - 2, width - 1] = best
                break
            for jb in range(0, width, _DP_BLOCK_SIZE):
                je = min(jb + _DP_BLOCK_SIZE, width)
                blen = je - jb
                b1 = buf1[:blen, :je]
                b2 = buf2[:blen, :je]
                f_ends = freq_f[p - 1 + jb : p - 1 + je, None]
                m_ends = mass_f[p - 1 + jb : p - 1 + je, None]
                uppers = domain_f[p - 1 + jb : p - 1 + je, None]
                np.subtract(f_ends, freq_f[p - 2 : p - 2 + je][None, :], out=b1)
                np.subtract(m_ends, mass_f[p - 2 : p - 2 + je][None, :], out=b2)
                np.divide(b2, uppers, out=b2)
                np.subtract(b1, b2, out=b1)
                np.add(previous[:je][None, :], b1, out=b1)
                for jj in range(blen):
                    b1[jj, jb + jj + 1 :] = np.inf
                bests = np.argmin(b1, axis=1)
                min_costs = b1[rows[:blen], bests]
                limits = min_costs + 8 * np.spacing(min_costs)
                tied_counts = np.count_nonzero(b1 <= limits[:, None], axis=1)
                for jj in np.flatnonzero(tied_counts > 1):
                    tied = np.flatnonzero(b1[jj] <= limits[jj])
                    j_cur = jb + int(jj)
                    bests[jj] = min(tied, key=lambda i, p_cur=p, j_cur=j_cur: historical_cost(p_cur, j_cur, int(i)))
                splits[p - 2, jb:je] = bests
                current[jb:je] = min_costs
            previous, current = current, previous
    else:
        current = np.empty(width)
        for p in range(2, num_part + 1):
            # Only the full domain is needed in the last row.
            start = width - 1 if p == num_part else 0
            for j in range(start, width):
                end = p - 1 + j
                left = slice(p - 2, end)
                upper = domain[end]
                # Cost of the last interval is sum((upper-size)*count) / upper.
                numerator = upper * (freq[end] - freq[left]) - (mass[end] - mass[left])
                costs = previous[: j + 1] + np.asarray(numerator / upper, dtype=float)
                best = costs.argmin()
                if int(upper) <= 2**53:
                    limit = costs[best] + 8 * np.spacing(costs[best])
                    tied = np.flatnonzero(costs <= limit)
                    if len(tied) > 1:
                        best = min(tied, key=lambda i, p_cur=p, j_cur=j: historical_cost(p_cur, j_cur, int(i)))
                splits[p - 2, j] = best
                current[j] = costs[best]
            previous, current = current, previous

    return [(sizes[a], sizes[b]) for a, b in boundaries(num_part, width - 1)][::-1]

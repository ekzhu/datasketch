import hashlib
import logging
import struct
from collections import Counter, deque
from collections.abc import Generator, Hashable, Iterable
from typing import Optional

import numpy as np

from datasketch.lsh import _OPTIMAL_PARAM_CHUNK, MinHashLSH, _gl_unit_quadrature, _resolve_prepickle, integrate
from datasketch.lshensemble_partition import optimal_partitions
from datasketch.minhash import MinHash, _check_scheme_consistency
from datasketch.storage import _RANDOM_NAME_LENGTH, _random_name

from .key_serialization import dumps_key

logger = logging.getLogger(__name__)


def _false_positive_probability(threshold, b, r, xq):
    """Compute the false positive probability given the containment threshold.
    xq is the ratio of x/q.
    """
    _probability = lambda t: 1 - (1 - (t / (1 + xq - t)) ** float(r)) ** float(b)
    if xq >= threshold:
        a, _err = integrate(_probability, 0.0, threshold)
        return a
    a, _err = integrate(_probability, 0.0, xq)
    return a


def _false_negative_probability(threshold, b, r, xq):
    """Compute the false negative probability given the containment threshold."""
    _probability = lambda t: 1 - (1 - (1 - (t / (1 + xq - t)) ** float(r)) ** float(b))
    if xq >= 1.0:
        a, _err = integrate(_probability, threshold, 1.0)
        return a
    if xq >= threshold:
        a, _err = integrate(_probability, threshold, xq)
        return a
    return 0.0


def _optimal_param(threshold, num_perm, max_r, xq, false_positive_weight, false_negative_weight):
    """Compute the optimal parameters that minimizes the weighted sum
    of probabilities of false positive and false negative.
    xq is the ratio of x/q.
    """
    bs = []
    rs = []
    for b in range(1, num_perm + 1):
        r_lim = min(max_r, num_perm // b)
        if r_lim >= 1:
            bs.append(np.full(r_lim, b, dtype=np.float64))
            rs.append(np.arange(1, r_lim + 1, dtype=np.float64))
    if not bs:
        return (0, 0)
    b_arr = np.concatenate(bs)
    r_arr = np.concatenate(rs)

    u, w = _gl_unit_quadrature()
    fp_upper = min(threshold, xq)
    has_fp = fp_upper > 0.0
    if has_fp:
        s_fp = fp_upper * u
        ratio_fp = s_fp / (1.0 + xq - s_fp)

    fn_upper = 1.0 if xq >= 1.0 else (xq if xq > threshold else threshold)
    fn_span = fn_upper - threshold
    has_fn = fn_span > 0.0
    if has_fn:
        s_fn = threshold + fn_span * u
        ratio_fn = s_fn / (1.0 + xq - s_fn)

    n = len(b_arr)
    errors = np.empty(n, dtype=np.float64)
    for start in range(0, n, _OPTIMAL_PARAM_CHUNK):
        end = min(start + _OPTIMAL_PARAM_CHUNK, n)
        b_c = b_arr[start:end, None]
        r_c = r_arr[start:end, None]
        err_c = np.zeros(end - start, dtype=np.float64)
        if has_fp:
            with np.errstate(divide="ignore"):
                fp_c = fp_upper * ((-np.expm1(b_c * np.log1p(-np.power(ratio_fp[None, :], r_c)))) @ w)
            err_c += fp_c * false_positive_weight
        if has_fn:
            with np.errstate(divide="ignore"):
                fn_c = fn_span * (np.exp(b_c * np.log1p(-np.power(ratio_fn[None, :], r_c))) @ w)
            err_c += fn_c * false_negative_weight
        errors[start:end] = err_c

    best_idx = int(np.argmin(errors))
    min_error = float(errors[best_idx])
    tied = np.flatnonzero(errors <= min_error + 1e-12)
    if num_perm > 512 or threshold < 1e-3 or threshold > 1.0 - 1e-3 or len(tied) > 1:
        best_error = float("inf")
        for idx in tied[:8]:
            b_val = int(b_arr[idx])
            r_val = int(r_arr[idx])
            fp_val = _false_positive_probability(threshold, b_val, r_val, xq) if has_fp else 0.0
            fn_val = _false_negative_probability(threshold, b_val, r_val, xq) if has_fn else 0.0
            error = fp_val * false_positive_weight + fn_val * false_negative_weight
            if error < best_error:
                best_error = error
                best_idx = int(idx)
    return (int(b_arr[best_idx]), int(r_arr[best_idx]))


class MinHashLSHEnsemble:
    """The :ref:`minhash_lsh_ensemble` index. It supports
    :ref:`containment` queries.
    The implementation is based on
    `E. Zhu et al. <http://www.vldb.org/pvldb/vol9/p1185-zhu.pdf>`_.

    Args:
        threshold (float): The Containment threshold between 0.0 and
            1.0. The initialized LSH Ensemble will be optimized for the threshold by
            minimizing the false positive and false negative.
        num_perm (int): The number of permutation functions used
            by the MinHash to be indexed. For weighted MinHash, this
            is the sample size (`sample_size`).
        num_part (int): The number of partitions in LSH Ensemble.
        m (int): The memory usage factor: an LSH Ensemble uses approximately
            `m` times more memory space than a MinHash LSH with the same number of
            sets indexed. The higher the `m` the better the accuracy.
        weights (Tuple[float, float]): Used to adjust the relative importance of
            minimizing false positive and false negative when optimizing
            for the Containment threshold. Similar to the `weights` parameter
            in :class:`datasketch.MinHashLSH`.
        storage_config (Optional[Dict]): Type of storage service to use for storing
            hashtables and keys.
            `basename` is an optional property whose value will be used as the prefix to
            stored keys. If this is not set, a random string will be generated instead. If you
            set this, you will be responsible for ensuring there are no key collisions.
            MongoDB storage is not supported.
            Cassandra limits table names to 48 characters. With Cassandra storage, the table
            names contain 32 hexadecimal digits of a SHA-256 digest of the `basename`, the
            partition and `r`, so a `basename` can have any length.
        prepickle (Optional[bool]): If True, pickle keys on insertion and unpickle
            them on query. Only use with trusted storage. Redis currently defaults
            to True with a FutureWarning. Other backends default to False.

    Note:
        Using more partitions (`num_part`) leads to better accuracy, at the
        expense of slower query performance.
        This is different from `the paper`_ and the `Go implementation`_, in which
        more partitions leads to better accuracy AND faster query performance,
        due to parallelism.

    .. note::
        With ``prepickle=True``, use supported built-in keys. For older
        indexes, see :ref:`lsh_key_compatibility` before upgrading.

    Note:
        More information about the parameter `m` can be found in the
        `Go implementation`_
        of LSH Ensemble, in which `m` is named `MaxK`.

    .. _`Go implementation`: https://github.com/ekzhu/lshensemble
    .. _`the paper`: http://www.vldb.org/pvldb/vol9/p1185-zhu.pdf

    """

    def __init__(
        self,
        threshold: float = 0.9,
        num_perm: int = 128,
        num_part: int = 16,
        m: int = 8,
        weights: tuple[float, float] = (0.5, 0.5),
        storage_config: Optional[dict] = None,
        prepickle: Optional[bool] = None,
    ) -> None:
        if threshold > 1.0 or threshold < 0.0:
            raise ValueError("threshold must be in [0.0, 1.0]")
        if num_perm < 2:
            raise ValueError("Too few permutation functions")
        if num_part < 1:
            raise ValueError("num_part must be at least 1")
        if m < 2 or m > num_perm:
            raise ValueError("m must be in the range of [2, num_perm]")
        if any(w < 0.0 or w > 1.0 for w in weights):
            raise ValueError("Weight must be in [0.0, 1.0]")
        if sum(weights) != 1.0:
            raise ValueError("Weights must sum to 1.0")
        storage_config = storage_config if storage_config else {"type": "dict"}
        if storage_config["type"] == "mongo":
            raise ValueError("MinHashLSHEnsemble does not support MongoDB storage")
        self.threshold = threshold
        self.h = num_perm
        self.m = m
        rs = self._init_optimal_params(weights)
        prepickle = _resolve_prepickle(prepickle, storage_config["type"])
        # Initialize multiple LSH indexes for each partition
        basename = storage_config.get("basename", _random_name(_RANDOM_NAME_LENGTH))
        self.indexes = [
            dict(
                (
                    r,
                    MinHashLSH(
                        num_perm=self.h,
                        params=(int(self.h / r), r),
                        storage_config=self._get_storage_config(basename, storage_config, partition, r),
                        prepickle=prepickle,
                    ),
                )
                for r in rs
            )
            for partition in range(0, num_part)
        ]
        self.lowers = [None for _ in self.indexes]
        self.uppers = [None for _ in self.indexes]

    def _init_optimal_params(self, weights):
        false_positive_weight, false_negative_weight = weights
        self.xqs = np.exp(np.linspace(-5, 5, 10))
        self.params = np.array(
            [
                _optimal_param(
                    self.threshold,
                    self.h,
                    self.m,
                    xq,
                    false_positive_weight,
                    false_negative_weight,
                )
                for xq in self.xqs
            ],
            dtype=int,
        )
        # Find all unique r
        rs = set()
        for _, r in self.params:
            rs.add(r)
        return rs

    def _get_optimal_param(self, x, q):
        i = np.searchsorted(self.xqs, float(x) / float(q), side="left")
        if i == len(self.params):
            i = i - 1
        return self.params[i]

    def _get_storage_config(self, basename, base_config, partition, r):
        config = dict(base_config)
        if base_config["type"] == "cassandra":
            # Table names allow 48 letters, digits and underscores. The longest name here has
            # 48 characters: "lsh_", 32 digits of the digest, "_bucket_" and 4 digits.
            digest = hashlib.sha256(struct.pack(">HH", partition, r) + basename).hexdigest()
            config["basename"] = digest[:32].encode("ascii")
        else:
            config["basename"] = b"-".join([basename, struct.pack(">H", partition), struct.pack(">H", r)])
        return config

    def index(self, entries: Iterable[tuple[Hashable, MinHash, int]]) -> None:
        """Index all sets given their keys, MinHashes, and sizes.
        It can be called only once after the index is created.

        Args:
            entries (Iterable[tuple[Hashable, MinHash, int]]): An iterable of
                tuples, each must be in the form of ``(key, minhash, size)``,
                where ``key`` is the unique
                identifier of a set, ``minhash`` is the MinHash of the set,
                and ``size`` is the size or number of unique items in the set.

        Raises:
            ValueError: If the index is not empty, ``entries`` is empty,
                a set size is not positive, a MinHash has the wrong length,
                MinHashes have mixed permutation schemes, or a key appears
                more than once.
            TypeError: If a key is unsupported with ``prepickle=True``, or
                non-dict storage requires byte keys and a key is not ``bytes``.

        """
        if not self.is_empty():
            raise ValueError("Cannot call index again on a non-empty index")
        if not isinstance(entries, list):
            queue = deque()
            for key, minhash, size in entries:
                if size <= 0:
                    raise ValueError("Set size must be positive")
                queue.append((key, minhash, size))
            entries = list(queue)
        elif any(size <= 0 for _, _, size in entries):
            raise ValueError("Set size must be positive")
        if len(entries) == 0:
            raise ValueError("entries is empty")
        # Check keys, lengths, and permutation schemes across all entries
        # before writing partitions: sets of different sizes go to different
        # partitions, which cannot see each other's keys or schemes.
        first_index = next(iter(self.indexes[0].values()))
        require_bytes_keys = getattr(first_index, "_require_bytes_keys", False)
        keys = set()
        scheme = None
        prepickle = getattr(first_index, "prepickle", False)
        for key, minhash, _ in entries:
            if len(minhash) != self.h:
                raise ValueError(f"Expecting minhash with length {self.h}, got {len(minhash)}")
            scheme = _check_scheme_consistency(scheme, minhash)
            if prepickle:
                dumps_key(key)
            if require_bytes_keys and not isinstance(key, bytes):
                raise TypeError(
                    f"prepickle=False requires bytes keys for non-dict storage, got {type(key).__name__}. "
                    "Either pass bytes keys or use prepickle=True for automatic serialization."
                )
            if key in keys:
                raise ValueError("The given key already exists")
            keys.add(key)
        # Create optimal partitions.
        sizes, counts = np.array(sorted(Counter(e[2] for e in entries).most_common())).T
        partitions = optimal_partitions(sizes, counts, len(self.indexes))
        for i, (lower, upper) in enumerate(partitions):
            self.lowers[i], self.uppers[i] = lower, upper
        # Insert into partitions.
        entries = sorted(entries, key=lambda e: e[2])
        curr_part = 0
        for key, minhash, size in entries:
            u = self.uppers[curr_part]
            if size > u:
                curr_part += 1
            for r in self.indexes[curr_part]:
                self.indexes[curr_part][r].insert(key, minhash)

    def query(self, minhash: MinHash, size: int) -> Generator[Hashable, None, None]:
        """Giving the MinHash and size of the query set, retrieve
        keys that references sets with containment with respect to
        the query set greater than the threshold.

        Args:
            minhash (MinHash): The MinHash of the query set.
            size (int): The size (number of unique items) of the query set.

        Returns:
            Generator[Hashable, None, None]: an iterator of keys.

        Raises:
            ValueError: If ``size`` is not positive. As with other generator
                errors, this is raised when the result is first iterated.

        """
        if size <= 0:
            raise ValueError("Query size must be positive")
        for i, index in enumerate(self.indexes):
            u = self.uppers[i]
            if u is None:
                continue
            b, r = self._get_optimal_param(u, size)
            # The permutation-scheme guard lives in the inner MinHashLSH
            # (_query_b calls _check_scheme_consistency), so it is checked
            # lazily as this generator is iterated and only for partitions
            # that have had an insert. A query reaching only empty partitions
            # returns nothing regardless, so it cannot yield wrong results.
            for key in index[r]._query_b(minhash, b):
                yield key

    def __contains__(self, key: Hashable) -> bool:
        """Args:
            key (hashable): The unique identifier of a set.

        Returns:
            bool: True only if the key exists in the index.

        """
        return any(any(key in index[r] for r in index) for index in self.indexes)

    def is_empty(self) -> bool:
        """Returns:
        bool: Check if the index is empty.

        """
        return all(all(index[r].is_empty() for r in index) for index in self.indexes)


if __name__ == "__main__":
    import numpy as np

    xqs = np.exp(np.linspace(-5, 5, 10))
    threshold = 0.5
    max_r = 8
    num_perm = 256
    false_negative_weight, false_positive_weight = 0.5, 0.5
    for xq in xqs:
        b, r = _optimal_param(threshold, num_perm, max_r, xq, false_positive_weight, false_negative_weight)
        logger.info("threshold: %.2f, xq: %.3f, b: %d, r: %d", threshold, xq, b, r)

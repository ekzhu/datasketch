from __future__ import annotations

import itertools
import math
import struct
import warnings
from collections.abc import Hashable
from contextlib import ExitStack
from numbers import Integral
from typing import Callable, List, Optional, Union

import numpy as np
from scipy.integrate import quad as integrate

from datasketch.minhash import _SCHEME_LEGACY, MinHash, _check_scheme_consistency
from datasketch.storage import (
    _BUCKET_NAME_SUFFIX,
    _DEFAULT_BUFFER_SIZE,
    _KEYS_NAME_SUFFIX,
    _RANDOM_NAME_LENGTH,
    DictListStorage,
    DictSetStorage,
    OrderedStorage,
    UnorderedStorage,
    _random_name,
    ordered_storage,
    unordered_storage,
)
from datasketch.weighted_minhash import WeightedMinHash

from .key_serialization import dumps_key, loads_key


def _resolve_prepickle(prepickle: Optional[bool], storage_type: str) -> bool:
    if prepickle is not None:
        return prepickle
    if storage_type not in ("redis", "aioredis"):
        return False
    warnings.warn(
        "prepickle defaults to True for Redis storage and will default to False in a later release. "
        "Set prepickle=True to keep using pickled keys only if you trust all writers, "
        "or prepickle=False to use byte keys.",
        FutureWarning,
        stacklevel=3,
    )
    return True


def _false_positive_probability(threshold, b, r):
    _probability = lambda s: 1 - (1 - s ** float(r)) ** float(b)
    a, _err = integrate(_probability, 0.0, threshold)
    return a


def _false_negative_probability(threshold, b, r):
    _probability = lambda s: 1 - (1 - (1 - s ** float(r)) ** float(b))
    a, _err = integrate(_probability, threshold, 1.0)
    return a


def _close_storages(storages):
    """Close all storages that have connections to close, even if one of them raises an error."""
    with ExitStack() as stack:
        for storage in storages:
            close = getattr(storage, "close", None)
            if close is not None:
                stack.callback(close)


def _optimal_param(threshold, num_perm, false_positive_weight, false_negative_weight):
    """Compute the optimal `MinHashLSH` parameter that minimizes the weighted sum
    of probabilities of false positive and false negative.
    """
    min_error = float("inf")
    opt = (0, 0)
    for b in range(1, num_perm + 1):
        max_r = int(num_perm / b)
        for r in range(1, max_r + 1):
            fp = _false_positive_probability(threshold, b, r)
            fn = _false_negative_probability(threshold, b, r)
            error = fp * false_positive_weight + fn * false_negative_weight
            if error < min_error:
                min_error = error
                opt = (b, r)
    return opt


def _reaches_recall(threshold, b, r, min_recall):
    """Whether a set at the threshold is returned with a probability of at least `min_recall`."""
    # The threshold is often a rounded decimal such as 0.1. Use the next float up and allow for the last digits, so
    # that a target that is met exactly is not missed. This can overstate the recall by a similarly tiny amount.
    band_match = math.nextafter(threshold, 1.0) ** r
    # 1 - (1 - band_match) ** b, without losing digits when band_match is small.
    recall = 1.0 if band_match == 1 else -math.expm1(b * math.log1p(-band_match))
    return recall >= min_recall or math.isclose(recall, min_recall, rel_tol=1e-15)


def _optimal_param_for_recall(threshold, num_perm, min_recall):
    """Compute the `MinHashLSH` parameter that minimizes the false positive
    probability among those that return a set at the threshold with a
    probability of at least `min_recall`.
    """
    min_error = float("inf")
    opt = None
    for r in range(1, num_perm // 2 + 1):
        for b in range(2, num_perm // r + 1):
            if _reaches_recall(threshold, b, r, min_recall):
                # More bands of the same size only add false positives.
                fp = _false_positive_probability(threshold, b, r)
                if fp < min_error:
                    min_error = fp
                    opt = (b, r)
                break
    if opt is None:
        raise ValueError(
            f"min_recall {min_recall} cannot be reached at threshold {threshold} with num_perm {num_perm}. "
            "Use a larger num_perm or a lower min_recall."
        )
    return opt


class MinHashLSH:
    """The :ref:`minhash_lsh` index.
    It supports query with `Jaccard similarity`_ threshold.
    Reference: `Chapter 3, Mining of Massive Datasets
    <http://www.mmds.org/>`_.

    Args:
        threshold (float): The Jaccard similarity threshold between 0.0 and
            1.0. The initialized MinHash LSH will be optimized for the threshold by
            minimizing the false positive and false negative.
        num_perm (int): The number of permutation functions used
            by the MinHash to be indexed. For weighted MinHash, this
            is the sample size (`sample_size`).
        weights (Tuple[float, float]): Used to adjust the relative importance of
            minimizing false positive and false negative when optimizing
            for the Jaccard similarity threshold.
            `weights` is a tuple in the format of
            :code:`(false_positive_weight, false_negative_weight)`.
        params (Optional[Tuple[int, int]]): The LSH parameters (i.e., number of bands and size
            of each bands). This is used to bypass the parameter optimization
            step in the constructor. `threshold` and `weights` will be ignored
            if this is given.
        storage_config (Optional[Dict]): Type of storage service to use for storing
            hashtables and keys.
            `basename` is an optional property whose value will be used as the prefix to
            stored keys. If this is not set, a random string will be generated instead. If you
            set this, you will be responsible for ensuring there are no key collisions.
        prepickle (Optional[bool]): If True, pickle keys on insertion and unpickle
            them on query. Only use with trusted storage. Redis currently defaults
            to True with a FutureWarning. Other backends default to False.
        hashfunc (Optional[Callable[[bytes], bytes]]): If a hash function is provided it will be used to
            compress the index keys to reduce the memory footprint. This could cause a higher
            false positive rate.
        min_recall (Optional[float]): If given, the optimizer only considers parameters that
            return a set whose Jaccard similarity equals `threshold` with at least this
            probability, and picks the one with the smallest probability of false positive.
            More similar sets are returned with a higher probability. Must be between 0.0 and
            1.0, exclusive. `weights` will be ignored if this is given. Cannot be combined with `params`.

    Note:
        `weights` must sum to 1.0, and the format is
        (false positive weight, false negative weight).
        For example, if minimizing false negative (or maintaining high recall) is more
        important, assign more weight toward false negative: weights=(0.4, 0.6).
        Try to live with a small difference between weights (i.e. < 0.5).

    .. note::
        With ``prepickle=True``, use supported built-in keys. For older
        indexes, see :ref:`lsh_key_compatibility` before upgrading.

    Examples:
        Create an index with 128 permutation functions optimized for Jaccard
        threshold 0.9:

        .. code-block:: python

            lsh = MinHashLSH(threshold=0.9, num_perm=128)
            print(lsh.b, lsh.r)
            # 5 25

        These parameters favor precision: a set with a Jaccard similarity of
        exactly 0.9 is returned with a probability of only 0.31. Use
        `min_recall` to return it with a probability of at least 0.95, at the
        cost of more candidates below the threshold:

        .. code-block:: python

            lsh = MinHashLSH(threshold=0.9, num_perm=128, min_recall=0.95)
            print(lsh.b, lsh.r)
            # 10 12

        The built-in optimizer will try to minimize the weighted sum of
        probabilities of false positive and false negative. The algorithm is
        a simple grid search over the space of possible parameters.

        Note that it is possible to get :attr:`b` (number of bands) and
        :attr:`r` (band size) that do not sum to :attr:`num_perm`, leading to
        unused permutation values in the indexed MinHash.
        This is because the optimizer only considers bands of
        the same size, and the number of bands is not necessarily a divisor of
        :attr:`num_perm`.

        Instead of using the built-in optimizer, you can customize the LSH
        parameters your self. The snippet below creates an index with 128
        permutation functions and 16 bands each with size 8, skipping the
        optimization step:

        .. code-block:: python

            lsh = MinHashLSH(num_perm=128, params=(16, 8))
            print(lsh.b, lsh.r)
            # 16 8

        Create an index backed by Redis storage:

        .. code-block:: python

            lsh = MinHashLSH(
                threshold=0.9,
                num_perm=128,
                prepickle=False,
                storage_config={
                    "type": "redis",
                    "basename": b"mylsh",  # optional, defaults to a random string.
                    "redis": {"host": "localhost", "port": 6379},
                },
            )

        The `basename` property is optional. It is used to generate key prefixes
        in the storage layer to uniquely identify data associated with this LSH.
        Thus, if you create a new LSH object with the same `basename`, you will
        be using the same underlying data in the storage layer associated with
        a previous LSH object. If you do not set this property, a random string
        will be generated instead.

    """

    def __init__(
        self,
        threshold: float = 0.9,
        num_perm: int = 128,
        weights: tuple[float, float] = (0.5, 0.5),
        params: Optional[tuple[int, int]] = None,
        storage_config: Optional[dict] = None,
        prepickle: Optional[bool] = None,
        hashfunc: Optional[Callable[[bytes], bytes]] = None,
        min_recall: Optional[float] = None,
    ) -> None:
        storage_config = storage_config if storage_config else {"type": "dict"}
        if storage_config["type"] == "mongo" and "collection_name" in storage_config.get("mongo", {}):
            raise ValueError(
                "A fixed collection_name would mix the keys and all bands in one MongoDB collection. "
                "Use collection_prefix instead."
            )
        self._buffer_size = _DEFAULT_BUFFER_SIZE
        if threshold > 1.0 or threshold < 0.0:
            raise ValueError("threshold must be in [0.0, 1.0]")
        if num_perm < 2:
            raise ValueError("Too few permutation functions")
        if any(w < 0.0 or w > 1.0 for w in weights):
            raise ValueError("Weight must be in [0.0, 1.0]")
        if sum(weights) != 1.0:
            raise ValueError("Weights must sum to 1.0")
        if min_recall is not None:
            if params is not None:
                raise ValueError("min_recall and params cannot be used together")
            if not 0.0 < min_recall < 1.0:
                raise ValueError("min_recall must be in (0.0, 1.0)")
        self.h = num_perm
        if params is not None:
            self.b, self.r = params
            if self.r < 1:
                raise ValueError("The number of rows in params must be positive")
            if self.b * self.r > num_perm:
                raise ValueError(
                    "The product of b and r in params is "
                    f"{self.b} * {self.r} = {self.b * self.r} -- it must be less than num_perm {num_perm}. "
                    "Did you forget to specify num_perm?"
                )
        elif min_recall is not None:
            self.b, self.r = _optimal_param_for_recall(threshold, num_perm, min_recall)
        else:
            false_positive_weight, false_negative_weight = weights
            self.b, self.r = _optimal_param(threshold, num_perm, false_positive_weight, false_negative_weight)
        if self.b < 2:
            raise ValueError("The number of bands are too small (b < 2)")

        self.prepickle = _resolve_prepickle(prepickle, storage_config["type"])
        self._require_bytes_keys = not (storage_config["type"] == "dict" or self.prepickle)

        self.hashfunc = hashfunc
        if hashfunc:
            self._H = self._hashed_byteswap
        else:
            self._H = self._byteswap

        basename = storage_config.get("basename", _random_name(_RANDOM_NAME_LENGTH))
        is_mongo = storage_config["type"] == "mongo"
        self.hashtables: List[UnorderedStorage] = []
        self.hashranges = [(i * self.r, (i + 1) * self.r) for i in range(self.b)]
        try:
            for i in range(self.b):
                suffix = str(i).encode("ascii") if is_mongo else struct.pack(">H", i)
                name = b"".join([basename, _BUCKET_NAME_SUFFIX, suffix])
                self.hashtables.append(unordered_storage(storage_config, name=name))
            self.keys: OrderedStorage = ordered_storage(storage_config, name=b"".join([basename, _KEYS_NAME_SUFFIX]))
        except BaseException:
            _close_storages(self.hashtables)
            raise
        # The permutation scheme of the indexed MinHash, learned from the
        # first insert. Note that an index attached to pre-existing external
        # storage (e.g. Redis) re-learns the scheme on its first insert.
        self._minhash_scheme: Optional[str] = None

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        in_memory = isinstance(self.keys, DictListStorage)
        if "_require_bytes_keys" not in state:
            # Pickled before version 1.8.0: apply the same rule as the constructor.
            self._require_bytes_keys = not (in_memory or self.prepickle)
        if "_minhash_scheme" not in state:
            # Pickled before version 2.0.0, when every MinHash used the legacy scheme.
            # External storage is not read here, it re-learns the scheme on its first insert.
            self._minhash_scheme = _SCHEME_LEGACY if in_memory and self.keys.size() > 0 else None

    def close(self) -> None:
        """Write buffered operations and close the connections of an index with MongoDB storage.

        The index cannot be used afterwards. Create an index with the same
        ``basename`` to open the stored data again. This method has no effect
        for the other storage types.
        """
        _close_storages([*self.hashtables, self.keys])

    @property
    def buffer_size(self) -> int:
        return self._buffer_size

    @buffer_size.setter
    def buffer_size(self, value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError("buffer_size must be a positive integer")
        value = int(value)
        self.keys.buffer_size = value
        for t in self.hashtables:
            t.buffer_size = value
        self._buffer_size = value

    def insert(
        self,
        key: Hashable,
        minhash: Union[MinHash, WeightedMinHash],
        check_duplication: bool = True,
    ):
        """Insert a key to the index, together with a MinHash or Weighted MinHash
        of the set referenced by the key.

        Args:
            key (Hashable): The unique identifier of the set.
            minhash (Union[MinHash, WeightedMinHash]): The MinHash of the set.
            check_duplication (bool): To avoid duplicate keys in the storage
                (`default=True`). It's recommended to not change the default, but
                if you want to avoid the overhead during insert you can set
                `check_duplication = False`.

        """
        self._insert(key, minhash, check_duplication=check_duplication, buffer=False)

    def merge(self, other: MinHashLSH, check_overlap: bool = False):
        """Merge the other MinHashLSH with this one, making this one the union
        of both.

        Note:
            The indexes must use the same number and size of bands, key
            serialization mode, band hash function, and byte-key requirements.
            Threshold, weights, and storage backend may differ when those
            effective index parameters are equivalent.

        Args:
            other (MinHashLSH): The other MinHashLSH.
            check_overlap (bool): Check if there are any overlapping keys before merging and raise if there are any.
                (`default=False`)

        Raises:
            ValueError: If the two MinHashLSH have different initialization
                parameters, or if `check_overlap` is `True` and there are overlapping keys.

        """
        self._merge(other, check_overlap=check_overlap, buffer=False)

    def insertion_session(self, buffer_size: int = _DEFAULT_BUFFER_SIZE) -> MinHashLSHInsertionSession:
        """Create a context manager for fast insertion into this index.

        Args:
            buffer_size (int): The buffer size for inserts (default 50000).

        Returns:
            MinHashLSHInsertionSession: The context manager.

        Example:
            Insert two sketches with byte keys into a Redis-backed index.

            .. code-block:: python

                from datasketch import MinHash, MinHashLSH

                config = {"type": "redis", "redis": {"host": "localhost", "port": 6379}}
                lsh = MinHashLSH(num_perm=128, storage_config=config, prepickle=False)
                with lsh.insertion_session() as session:
                    for key, text in [(b"doc-1", b"red apple"), (b"doc-2", b"green apple")]:
                        sketch = MinHash(num_perm=128)
                        sketch.update_batch(text.split())
                        session.insert(key, sketch)

        """
        return MinHashLSHInsertionSession(self, buffer_size=buffer_size)

    def deletion_session(self, buffer_size: int = _DEFAULT_BUFFER_SIZE) -> MinHashLSHDeletionSession:
        """Create a context manager for fast deletion from this index.

        Args:
            buffer_size (int): The buffer size for deletions (default 50000).

        Returns:
            MinHashLSHDeletionSession: The context manager.

        Example:
            Remove the byte keys inserted in the :meth:`insertion_session` example.

            .. code-block:: python

                with lsh.deletion_session() as session:
                    for key in [b"doc-1", b"doc-2"]:
                        session.remove(key)

        """
        return MinHashLSHDeletionSession(self, buffer_size=buffer_size)

    def _insert(
        self,
        key: Hashable,
        minhash: Union[MinHash, WeightedMinHash],
        check_duplication: bool = True,
        buffer: bool = False,
    ):
        if len(minhash) != self.h:
            raise ValueError("Expecting minhash with length %d, got %d" % (self.h, len(minhash)))
        self._minhash_scheme = _check_scheme_consistency(getattr(self, "_minhash_scheme", None), minhash)
        if self._require_bytes_keys and not isinstance(key, bytes):
            raise TypeError(
                f"prepickle=False requires bytes keys for non-dict storage, got {type(key).__name__}. "
                "Either pass bytes keys or use prepickle=True for automatic serialization."
            )
        if self.prepickle:
            key = dumps_key(key)
        if check_duplication and key in self.keys:
            raise ValueError("The given key already exists")
        Hs = [self._H(minhash.hashvalues[start:end]) for start, end in self.hashranges]
        self.keys.insert(key, *Hs, buffer=buffer)
        for H, hashtable in zip(Hs, self.hashtables):
            hashtable.insert(H, key, buffer=buffer)

    def __equivalent(self, other: MinHashLSH) -> bool:
        """Returns:
        bool: Whether stored keys and band hashes can be copied safely.

        """
        return (
            type(self) is type(other)
            and self.h == other.h
            and self.b == other.b
            and self.r == other.r
            and self.prepickle == other.prepickle
            and self.hashfunc is other.hashfunc
            and self._require_bytes_keys == other._require_bytes_keys
        )

    def _merge(self, other: MinHashLSH, check_overlap: bool = False, buffer: bool = False) -> None:
        if self.__equivalent(other):
            known, other_known = getattr(self, "_minhash_scheme", None), getattr(other, "_minhash_scheme", None)
            if known is not None and other_known is not None and known != other_known:
                raise ValueError(
                    "Cannot merge MinHashLSH indexed with MinHash scheme %r into one indexed with scheme %r"
                    % (other_known, known)
                )
            if check_overlap and set(self.keys).intersection(set(other.keys)):
                raise ValueError("The keys are overlapping, duplicate key exists.")
            if known is None:
                self._minhash_scheme = other_known
            for key in other.keys:
                Hs = other.keys.get(key)
                self.keys.insert(key, *Hs, buffer=buffer)
                for H, hashtable in zip(Hs, itertools.cycle(self.hashtables)):
                    hashtable.insert(H, key, buffer=buffer)
        else:
            if type(self) is not type(other):
                raise ValueError(f"Cannot merge type MinHashLSH and type {type(other).__name__}.")
            raise ValueError("Cannot merge MinHashLSH with different initialization parameters.")

    def query(self, minhash) -> list[Hashable]:
        """Giving the MinHash of the query set, retrieve
        the keys that reference sets with Jaccard
        similarities likely greater than the threshold.

        Results are based on minhash segment collision
        and are thus approximate. For more accurate results,
        filter again with :meth:`MinHash.jaccard`. For exact results,
        filter by computing Jaccard similarity using original sets.

        Args:
            minhash (MinHash): The MinHash of the query set.

        Returns:
            list: a list of unique keys.

        Example:
            Query and rank results using :meth:`MinHash.jaccard`.

            .. code-block:: python

                from datasketch import MinHash, MinHashLSH
                import numpy as np

                # Generate 100 random MinHashes.
                minhashes = MinHash.bulk(np.random.randint(low=0, high=30, size=(100, 10)), num_perm=128)

                # Create LSH index.
                lsh = MinHashLSH(threshold=0.5, num_perm=128)
                for i, m in enumerate(minhashes):
                    lsh.insert(i, m)

                # Get the initial results from LSH.
                query = minhashes[0]
                results = lsh.query(query)

                # Rank results using Jaccard similarity estimated by MinHash.
                results = [(query.jaccard(minhashes[key]), key) for key in results]
                results.sort(reverse=True)
                print(results)

            Output:

            .. code-block::

                [(1.0, 0), (0.421875, 4), (0.4140625, 19), (0.359375, 58),
                 (0.3359375, 78), (0.265625, 62), (0.2578125, 11), (0.25, 98), (0.171875, 21)]

            Note that although the threshold is set to 0.5, the results are not
            guaranteed to be above 0.5 because the LSH index is approximate and
            the Jaccard similarity is estimated by MinHash.

        """
        if len(minhash) != self.h:
            raise ValueError("Expecting minhash with length %d, got %d" % (self.h, len(minhash)))
        _check_scheme_consistency(getattr(self, "_minhash_scheme", None), minhash)
        candidates: set[Hashable] | None = None
        for H, hashtable in zip(self._band_hashes(minhash), self.hashtables):
            if type(hashtable) is DictSetStorage or type(hashtable) is DictListStorage:
                bucket = hashtable._dict.get(H)
            else:
                bucket = hashtable.get(H)
            if bucket:
                if candidates is None:
                    candidates = set(bucket)
                else:
                    candidates.update(bucket)
        if not candidates:
            return []
        if self.prepickle:
            return [loads_key(key) for key in candidates]
        return list(candidates)

    def add_to_query_buffer(self, minhash: Union[MinHash, WeightedMinHash]) -> None:
        """Giving the MinHash of the query set, buffer
        queries to retrieve the keys that references
        sets with Jaccard similarities greater than
        the threshold.

        Buffered queries can be executed using
        :meth:`collect_query_buffer`. The combination of these
        functions is way faster if cassandra backend
        is used with `shared_buffer`.

        Args:
            minhash (MinHash): The MinHash of the query set.

        """
        if len(minhash) != self.h:
            raise ValueError("Expecting minhash with length %d, got %d" % (self.h, len(minhash)))
        _check_scheme_consistency(getattr(self, "_minhash_scheme", None), minhash)
        for H, hashtable in zip(self._band_hashes(minhash), self.hashtables):
            hashtable.add_to_select_buffer([H])

    def collect_query_buffer(self) -> list[Hashable]:
        """Execute and return buffered queries given
        by :meth:`add_to_query_buffer`.

        If multiple query MinHash were added to the query buffer,
        the intersection of the results of all query MinHash will be returned.

        Returns:
            list: a list of unique keys.

        """
        collected_result_lists = [hashtable.collect_select_buffer() for hashtable in self.hashtables]
        if not any(collected_result_lists):
            return []

        num_queries = min(len(band_results) for band_results in collected_result_lists)
        if num_queries == 0:
            return []

        # Each buffered query matches the union of its bands; across multiple
        # buffered queries we return the intersection. Seed each query's union
        # from its largest band and short-circuit as soon as the running
        # intersection becomes empty or a query has no band hits.
        candidates: set[Hashable] | None = None
        for q_idx in range(num_queries):
            max_band = None
            max_len = 0
            total_len = 0
            for band_results in collected_result_lists:
                band_res = band_results[q_idx]
                n = len(band_res)
                if n:
                    total_len += n
                    if n > max_len:
                        max_len = n
                        max_band = band_res
            if max_band is None:
                return []
            if candidates is not None and len(candidates) * len(collected_result_lists) < total_len:
                survivors = set()
                for key in candidates:
                    for band_results in collected_result_lists:
                        if key in band_results[q_idx]:
                            survivors.add(key)
                            break
                candidates = survivors
            else:
                query_candidates = set(max_band)
                for band_results in collected_result_lists:
                    band_res = band_results[q_idx]
                    if band_res is not max_band and band_res:
                        query_candidates.update(band_res)
                if candidates is None:
                    candidates = query_candidates
                else:
                    candidates.intersection_update(query_candidates)
            if not candidates:
                return []

        if self.prepickle:
            return [loads_key(key) for key in candidates]
        return list(candidates)

    def __contains__(self, key: Hashable) -> bool:
        """Args:
            key (Hashable): The unique identifier of a set.

        Returns:
            bool: True only if the key exists in the index.

        """
        if self.prepickle:
            key = dumps_key(key)
        return key in self.keys

    def remove(self, key: Hashable) -> None:
        """Remove the key from the index.

        Args:
            key (Hashable): The unique identifier of a set.

        Raises:
            ValueError: If the key does not exist.

        """
        self._remove(key, buffer=False)

    def _remove(self, key: Hashable, buffer: bool = False) -> None:
        """Internal remove method with optional buffering support.

        Args:
            key (Hashable): The unique identifier of a set.
            buffer (bool): If True, buffer the removal operations.

        Raises:
            ValueError: If the key does not exist.

        """
        if self.prepickle:
            key = dumps_key(key)
        if key not in self.keys:
            raise ValueError("The given key does not exist")
        # A merged key holds b hashes per merged entry, so hash i is in band i % b.
        # In an index merged with version 2.1.0 or earlier, the key can be missing from some buckets.
        for i, H in dict.fromkeys((i % self.b, H) for i, H in enumerate(self.keys[key])):
            hashtable = self.hashtables[i]
            hashtable.remove_val(H, key, buffer=buffer)
            if not hashtable.get(H):
                hashtable.remove(H, buffer=buffer)
        self.keys.remove(key, buffer=buffer)

    def clear(self) -> None:
        """Remove every indexed key and bucket, leaving the index ready for reuse.

        External storage is shared by indexes with the same basename. Finish
        buffered queries and write sessions, and ensure other clients are not
        using the index while it is being cleared.
        """
        for hashtable in self.hashtables:
            hashtable._clear()
        self.keys._clear()
        self._minhash_scheme = None

    def is_empty(self) -> bool:
        """Returns:
        bool: `True` only if the index is empty.

        """
        return any(t.size() == 0 for t in self.hashtables)

    def _byteswap(self, hs):
        return hs.byteswap().tobytes()

    def _hashed_byteswap(self, hs):
        if self.hashfunc is None:
            raise RuntimeError("Hash function not configured.")
        return self.hashfunc(hs.byteswap().tobytes())

    def _band_hashes(self, minhash: Union[MinHash, WeightedMinHash], b: Optional[int] = None) -> list[bytes]:
        hv = minhash.hashvalues
        if (
            type(hv) is np.ndarray
            and getattr(self._H, "__func__", None) is MinHashLSH._byteswap
            and getattr(self._H, "__self__", None) is self
        ):
            n_bands = self.b if b is None else b
            n_rows = n_bands * self.r
            sub = hv[:n_rows]
            if not sub.flags.c_contiguous:
                sub = np.ascontiguousarray(sub)
            raw = sub.byteswap().tobytes()
            if n_rows == 0:
                return [b""] * n_bands
            band_bytes = self.r * (sub.nbytes // n_rows)
            return [raw[off : off + band_bytes] for off in range(0, n_bands * band_bytes, band_bytes)]
        ranges = self.hashranges if b is None else self.hashranges[:b]
        return [self._H(hv[start:end]) for start, end in ranges]

    def _query_b(self, minhash, b):
        if len(minhash) != self.h:
            raise ValueError("Expecting minhash with length %d, got %d" % (self.h, len(minhash)))
        _check_scheme_consistency(getattr(self, "_minhash_scheme", None), minhash)
        if b > len(self.hashtables):
            raise ValueError("b must be less or equal to the number of hash tables")
        candidates: set[Hashable] | None = None
        for H, hashtable in zip(self._band_hashes(minhash, b), self.hashtables[:b]):
            if type(hashtable) is DictSetStorage or type(hashtable) is DictListStorage:
                bucket = hashtable._dict.get(H)
            elif H in hashtable:
                bucket = hashtable[H]
            else:
                bucket = None
            if bucket:
                if candidates is None:
                    candidates = set(bucket)
                else:
                    candidates.update(bucket)
        if not candidates:
            return set()
        if self.prepickle:
            return {loads_key(key) for key in candidates}
        return candidates

    def count(self) -> int:
        """Return the number of stored key records, excluding pending writes."""
        return self.keys.size()

    def get_counts(self) -> list[dict[Hashable, int]]:
        """Returns a list of length :attr:`b` (i.e., number of hash tables) with
        each element a dictionary mapping hash table bucket key to the number
        of indexed keys stored under each bucket.

        Returns:
            list: a list of dictionaries.

        """
        return [hashtable.itemcounts() for hashtable in self.hashtables]

    def get_subset_counts(self, *keys: Hashable) -> list[dict[Hashable, int]]:
        """Returns the bucket allocation counts (see :meth:`get_counts` above)
        restricted to the list of keys given.

        Args:
            keys (Hashable) : the keys for which to get the bucket allocation
                counts.

        Returns:
            list: a list of dictionaries.

        """
        key_set = [dumps_key(key) for key in set(keys)] if self.prepickle else list(set(keys))
        b = self.b
        counts: list[dict[Hashable, int]] = [{} for _ in range(b)]
        Hss = self.keys.getmany(*key_set)
        for Hs in Hss:
            if len(Hs) == b:
                for band, H in zip(counts, Hs):
                    band[H] = band.get(H, 0) + 1
            elif Hs:
                seen: set[tuple[int, Hashable]] = set()
                for i, H in enumerate(Hs):
                    band_idx = i % b
                    pair = (band_idx, H)
                    if pair not in seen:
                        seen.add(pair)
                        band = counts[band_idx]
                        band[H] = band.get(H, 0) + 1
        return counts


class MinHashLSHInsertionSession:
    """Context manager for batch insertion of documents into a MinHashLSH.

    Args:
        lsh (MinHashLSH): The MinHashLSH to insert into.
        buffer_size (int): The buffer size for insert_session mode.

    """

    def __init__(self, lsh: MinHashLSH, buffer_size: int):
        self.lsh = lsh
        self.lsh.buffer_size = buffer_size

    def __enter__(self) -> MinHashLSHInsertionSession:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        self.lsh.keys.empty_buffer()
        for hashtable in self.lsh.hashtables:
            hashtable.empty_buffer()

    def insert(
        self,
        key: Hashable,
        minhash: Union[MinHash, WeightedMinHash],
        check_duplication=True,
    ) -> None:
        """Insert a unique key to the index, together
        with a MinHash (or weighted MinHash) of the set referenced by
        the key.

        Args:
            key (Hashable): The unique identifier of the set.
            minhash (Union[MinHash, WeightedMinhash]): The MinHash of the set.

        """
        self.lsh._insert(key, minhash, check_duplication=check_duplication, buffer=True)


class MinHashLSHDeletionSession:
    """Context manager for batch deletion of documents from a MinHashLSH.

    Args:
        lsh (MinHashLSH): The MinHashLSH to delete from.
        buffer_size (int): The buffer size for deletion operations.

    """

    def __init__(self, lsh: MinHashLSH, buffer_size: int):
        self.lsh = lsh
        self.lsh.buffer_size = buffer_size

    def __enter__(self) -> MinHashLSHDeletionSession:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        self.lsh.keys.empty_buffer()
        for hashtable in self.lsh.hashtables:
            hashtable.empty_buffer()

    def remove(self, key: Hashable) -> None:
        """Remove a key from the index.

        Args:
            key (Hashable): The unique identifier to remove.

        Raises:
            ValueError: If the key does not exist.

        """
        self.lsh._remove(key, buffer=True)

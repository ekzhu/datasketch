from bisect import bisect_left, insort
from collections import defaultdict
from collections.abc import Hashable
from heapq import nlargest
from operator import index, itemgetter
from typing import Optional

import numpy as np

from datasketch.minhash import MinHash, _check_scheme_consistency


class MinHashLSHForest:
    """The LSH Forest for MinHash. It supports top-k query in Jaccard
    similarity.
    Instead of using prefix trees as described in the original LSH Forest
    paper by Bawa et al. (WWW 2005),
    I use a sorted array to store the hash values in every
    hash table.

    Args:
        num_perm (int): The number of permutation functions used
            by the MinHash to be indexed. For weighted MinHash, this
            is the sample size (`sample_size`).
        l (int): The number of prefix trees as described in the
            paper.

    Note:
        The MinHash LSH Forest also works with weighted Jaccard similarity
        and weighted MinHash without modification.

    """

    def __init__(self, num_perm: int = 128, l: int = 8) -> None:
        if l <= 0 or num_perm <= 0:
            raise ValueError("num_perm and l must be positive")
        if l > num_perm:
            raise ValueError("l cannot be greater than num_perm")
        # Number of prefix trees
        self.l = l
        # Maximum depth of the prefix tree
        self.k = int(num_perm / l)
        self.hashtables = [defaultdict(list) for _ in range(self.l)]
        self.hashranges = [(i * self.k, (i + 1) * self.k) for i in range(self.l)]
        self.keys = dict()
        # This is the sorted array implementation for the prefix trees
        self.sorted_hashtables = [[] for _ in range(self.l)]
        # The permutation scheme of the indexed MinHash, learned on first add.
        self._minhash_scheme = None
        # Keys added since the last index() call. Queries skip them, because a
        # new key that shares a band with an indexed key is already reachable
        # through that band's bucket.
        self._unindexed_keys = set()

    def add(self, key: Hashable, minhash: MinHash) -> None:
        """Add a unique key, together
        with a MinHash (or weighted MinHash) of the set referenced by the key.

        Note:
            The key won't be searchbale until the
            :meth:`index` method is called.

        Args:
            key (Hashable): The unique identifier of the set.
            minhash (MinHash): The MinHash of the set.

        """
        if len(minhash) < self.k * self.l:
            raise ValueError("The num_perm of MinHash out of range")
        self._minhash_scheme = _check_scheme_consistency(getattr(self, "_minhash_scheme", None), minhash)
        if key in self.keys:
            raise ValueError("The given key has already been added")
        hashvalues = minhash.hashvalues
        self.keys[key] = [self._H(hashvalues[start:end]) for start, end in self.hashranges]
        if hashvalues.shape[1:] == (2,) and hashvalues.dtype.kind == "i" and hashvalues.dtype.itemsize in (4, 8):
            # Keep int32 metadata in its original pickle field for older readers.
            field = "_int32_pair_dtypes" if hashvalues.dtype.itemsize == 4 else "_int64_pair_dtypes"
            self.__dict__.setdefault(field, {})[key] = hashvalues.dtype
        # Forests pickled by older versions do not have this attribute.
        self.__dict__.setdefault("_unindexed_keys", set()).add(key)
        pending = self.__dict__.get("_pending_buckets")
        if pending is None:
            pending = [set() for _ in range(self.l)]
            self.__dict__["_pending_buckets"] = pending
        for i, (H, hashtable) in enumerate(zip(self.keys[key], self.hashtables)):
            bucket = hashtable[H]
            if not bucket:
                pending[i].add(H)
            bucket.append(key)

    def index(self) -> None:
        """Index all the keys added so far and make them searchable."""
        pending = self.__dict__.get("_pending_buckets")
        for i, hashtable in enumerate(self.hashtables):
            ht_sorted = self.sorted_hashtables[i]
            if not ht_sorted:
                self.sorted_hashtables[i] = sorted(hashtable)
                if pending is not None:
                    pending[i].clear()
            elif pending is None:
                self.sorted_hashtables[i] = sorted(hashtable)
            else:
                new_keys = pending[i]
                if new_keys:
                    n_new = len(new_keys)
                    if n_new <= 32 and len(ht_sorted) >= 64:
                        for H in sorted(new_keys):
                            insort(ht_sorted, H)
                    else:
                        ht_sorted.extend(sorted(new_keys))
                        ht_sorted.sort()
                    new_keys.clear()
        self._unindexed_keys = set()

    def _query(self, hash_bands, prefix_size, scanned):
        unindexed = getattr(self, "_unindexed_keys", ())
        trees = zip(self.sorted_hashtables, hash_bands, self.hashtables)
        for tree, (ht, band, hashtable) in enumerate(trees):
            prefix = band[:prefix_size]
            start = pos = bisect_left(ht, prefix)
            # Shortening the prefix expands a contiguous range on both
            # sides. Visit new buckets in order, skipping the previous range.
            left, right = scanned[tree]
            while pos < len(ht) and ht[pos].startswith(prefix):
                if pos == left and left < right:
                    pos = right
                    continue
                bucket = hashtable[ht[pos]]
                if unindexed:
                    for key in bucket:
                        if key not in unindexed:
                            yield key
                else:
                    yield from bucket
                pos += 1
            scanned[tree] = (start, pos)

    def query(self, minhash: MinHash, k: int) -> list[Hashable]:
        """Return the approximate top-k keys that have the
        (approximately) highest Jaccard similarities to the query set.

        Args:
            minhash (MinHash): The MinHash of the query set.
            k (int): The maximum number of keys to return.

        Returns:
            list[Hashable]: list of at most k keys.

        Note:
            Tip for improving accuracy:
            you can use a multiple of `k` (e.g., `2*k`) in the argument,
            compute the exact (or approximate using MinHash) Jaccard
            similarities of the sets referenced by the returned keys,
            from which you then take the final top-k. This is often called
            "post-processing". Because the total number of similarity
            computations is still bounded by a constant multiple of `k`, the
            performance won't degrade too much -- however you do have to keep
            the original sets (or MinHashes) around some where so that you
            can make references to them.

        """
        if k <= 0:
            raise ValueError("k must be positive")
        if len(minhash) < self.k * self.l:
            raise ValueError("The num_perm of MinHash out of range")
        _check_scheme_consistency(getattr(self, "_minhash_scheme", None), minhash)
        # A shorter prefix can reuse the bytes of the whole band instead of
        # byte-swapping and serializing a new NumPy slice at each search depth.
        hash_bands = self._band_hashes(minhash.hashvalues)
        bytes_per_row = len(hash_bands[0]) // self.k
        mv_bands = [memoryview(band) for band in hash_bands]
        results: set[Hashable] = set()
        sorted_hts = self.sorted_hashtables
        hashtables = self.hashtables
        n_trees = self.l
        lefts = [0] * n_trees
        rights = [0] * n_trees
        unindexed = getattr(self, "_unindexed_keys", ())
        first = True
        r = self.k
        while r > 0:
            prefix_size = r * bytes_per_row
            for tree in range(n_trees):
                ht = sorted_hts[tree]
                n_ht = len(ht)
                if not n_ht:
                    continue
                mv_p = mv_bands[tree][:prefix_size]
                hashtable = hashtables[tree]
                if first:
                    pos = bisect_left(ht, hash_bands[tree][:prefix_size])
                    lefts[tree] = pos
                    while pos < n_ht and memoryview(ht[pos])[:prefix_size] == mv_p:
                        bucket = hashtable[ht[pos]]
                        if unindexed:
                            for key in bucket:
                                if key not in unindexed:
                                    results.add(key)
                                    if len(results) >= k:
                                        return list(results)
                        elif len(results) + len(bucket) < k:
                            results.update(bucket)
                        else:
                            for key in bucket:
                                results.add(key)
                                if len(results) >= k:
                                    return list(results)
                        pos += 1
                    rights[tree] = pos
                else:
                    old_left = lefts[tree]
                    old_right = rights[tree]
                    if old_left > 0 and memoryview(ht[old_left - 1])[:prefix_size] == mv_p:
                        new_left = bisect_left(ht, hash_bands[tree][:prefix_size], 0, old_left)
                        lefts[tree] = new_left
                        for pos in range(new_left, old_left):
                            bucket = hashtable[ht[pos]]
                            if unindexed:
                                for key in bucket:
                                    if key not in unindexed:
                                        results.add(key)
                                        if len(results) >= k:
                                            return list(results)
                            elif len(results) + len(bucket) < k:
                                results.update(bucket)
                            else:
                                for key in bucket:
                                    results.add(key)
                                    if len(results) >= k:
                                        return list(results)
                    if old_right < n_ht and memoryview(ht[old_right])[:prefix_size] == mv_p:
                        pos = old_right
                        while pos < n_ht and memoryview(ht[pos])[:prefix_size] == mv_p:
                            bucket = hashtable[ht[pos]]
                            if unindexed:
                                for key in bucket:
                                    if key not in unindexed:
                                        results.add(key)
                                        if len(results) >= k:
                                            return list(results)
                            elif len(results) + len(bucket) < k:
                                results.update(bucket)
                            else:
                                for key in bucket:
                                    results.add(key)
                                    if len(results) >= k:
                                        return list(results)
                            pos += 1
                        rights[tree] = pos
            first = False
            r -= 1
        return list(results)

    def query_ranked(
        self, minhash: MinHash, k: int, *, num_candidates: Optional[int] = None
    ) -> list[tuple[Hashable, float]]:
        """Return up to k (key, estimated Jaccard similarity) pairs, highest first.

        Rerank the keys returned by :meth:`query` using the sketch rows stored
        in the forest. Set ``num_candidates`` to control the search budget
        (default: twice k). Ties may be returned in any order.

        Only indexed rows contribute to the estimate: if the sketch length
        is not divisible by the number of trees, trailing rows are ignored.
        As with :meth:`query`, sketches must use the same seed and format.
        """
        k = index(k)
        if k <= 0:
            raise ValueError("k must be positive")
        num_candidates = 2 * k if num_candidates is None else index(num_candidates)
        if num_candidates < k:
            raise ValueError("num_candidates must be at least k")

        candidates = self.query(minhash, num_candidates)
        if not candidates:
            return []
        rows = minhash.hashvalues[: self.k * self.l]
        # One sample of a weighted MinHash is a pair; compare the whole row.
        row_dtype = np.dtype("V%d" % (rows.nbytes // len(rows)))
        query_rows = np.frombuffer(self._H(rows), dtype=row_dtype)
        n_rows = len(query_rows)
        segment_width = self.k * row_dtype.itemsize
        scores = []
        keys_map = self.keys
        for key in candidates:
            segments = keys_map[key]
            if any(len(segment) != segment_width for segment in segments):
                raise ValueError("Query and indexed sketches must use the same hash row format")
            stored_rows = np.frombuffer(b"".join(segments), dtype=row_dtype)
            scores.append((key, float(np.count_nonzero(stored_rows == query_rows) / n_rows)))
        if k * 4 < len(scores):
            return nlargest(k, scores, key=itemgetter(1))
        return sorted(scores, key=itemgetter(1), reverse=True)[:k]

    def get_minhash_hashvalues(self, key: Hashable) -> np.ndarray:
        """Return the hash values for a key in the LSHForest.

        The returned array can reconstruct a MinHash or WeightedMinHash
        for Jaccard similarity checks on query results. WeightedMinHash values
        stored as signed 32- or 64-bit pairs have shape ``(self.k * self.l, 2)``.
        Newly indexed pairs retain their dtype and byte order. Without recorded layout
        information, eight-byte rows are read as uint64 scalars and sixteen-byte rows as
        native int64 pairs. Rebuild the forest from the original sketches if these defaults
        do not match the stored data.

        Args:
            key (Hashable): The key whose MinHash hashvalues we want to retrieve.

        Returns:
            hashvalues: The hashvalues for the MinHash object corresponding to the given key.

        """
        byteslist = self.keys.get(key, None)
        if byteslist is None:
            raise KeyError(f"The provided key does not exist in the LSHForest: {key}")
        pair_dtype = getattr(self, "_int32_pair_dtypes", {}).get(key)
        if pair_dtype is None:
            pair_dtype = getattr(self, "_int64_pair_dtypes", {}).get(key)
        dtypes = (
            {2 * pair_dtype.itemsize: pair_dtype}
            if pair_dtype is not None
            else {4: np.uint32, 8: np.uint64, 16: np.int64}
        )
        segment_size = len(byteslist[0])
        bytes_per_value, remainder = divmod(segment_size, self.k)
        if remainder != 0 or bytes_per_value not in dtypes:
            raise ValueError(f"Stored hash segment of {segment_size} bytes is not {self.k} values of a supported width")
        if any(len(item) != segment_size for item in byteslist):
            raise ValueError("Stored hash segments have inconsistent sizes")
        dtype = dtypes[bytes_per_value]
        # unswap the bytes in one contiguous buffer, as their representation is flipped during storage
        hashvalues = np.frombuffer(b"".join(byteslist), dtype=dtype).byteswap().copy()
        if pair_dtype is not None or bytes_per_value == 16:
            return hashvalues.reshape(-1, 2)
        return hashvalues

    def is_empty(self) -> bool:
        """Check whether there is any searchable keys in the index.
        Note that keys won't be searchable until `index` is called.

        Returns:
            bool: True if there is no searchable key in the index.

        """
        return any(len(t) == 0 for t in self.sorted_hashtables)

    def _H(self, hs):
        return hs.byteswap().tobytes()

    def _band_hashes(self, hashvalues: np.ndarray) -> list[bytes]:
        if type(hashvalues) is np.ndarray and getattr(self._H, "__func__", None) is MinHashLSHForest._H:
            n_rows = self.k * self.l
            sub = hashvalues[:n_rows]
            if not sub.flags.c_contiguous:
                sub = np.ascontiguousarray(sub)
            raw = sub.byteswap().tobytes()
            band_bytes = len(raw) // self.l
            return [raw[off : off + band_bytes] for off in range(0, len(raw), band_bytes)]
        return [self._H(hashvalues[start:end]) for start, end in self.hashranges]

    def __contains__(self, key: Hashable) -> bool:
        """Returns:
        bool: True only if the key has been added to the index.

        """
        return key in self.keys

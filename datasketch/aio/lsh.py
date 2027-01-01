"""Asynchronous MinHash LSH implementation.

This module provides AsyncMinHashLSH for use with async storage backends
like MongoDB (via PyMongo Async) and Redis (via redis.asyncio).
"""

import asyncio
from contextlib import AsyncExitStack
from itertools import chain, islice
from numbers import Integral
from typing import Optional

from datasketch.aio.storage import (
    async_ordered_storage,
    async_unordered_storage,
)
from datasketch.lsh import _optimal_param, _resolve_prepickle
from datasketch.minhash import _check_scheme_consistency
from datasketch.storage import (
    _BUCKET_NAME_SUFFIX,
    _KEYS_NAME_SUFFIX,
    _RANDOM_NAME_LENGTH,
    _random_name,
    unordered_storage,
)

from ..key_serialization import dumps_key, loads_key


async def _gather_or_cancel(coros):
    """Cancel and drain sibling operations before propagating a failure."""
    tasks = []
    try:
        for coro in coros:
            tasks.append(asyncio.create_task(coro))
        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


def _reject_fixed_collection(storage_config):
    if storage_config["type"] == "aiomongo" and "collection_name" in storage_config.get("mongo", {}):
        raise ValueError(
            "A fixed collection_name would mix the keys and all bands in one MongoDB collection. "
            "Use collection_prefix instead."
        )


async def _open_storages(coros):
    """Close the storages that opened when one of them fails."""
    tasks = []
    try:
        for coro in coros:
            tasks.append(asyncio.create_task(coro))
        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        results = await asyncio.gather(*tasks, return_exceptions=True)
        async with AsyncExitStack() as cleanup:
            for storage in results:
                if not isinstance(storage, BaseException):
                    cleanup.push_async_callback(storage.close)
        raise


class AsyncMinHashLSH:
    """Asynchronous MinHashLSH index.

    Redis currently defaults to ``prepickle=True`` with a ``FutureWarning``.
    MongoDB defaults to ``False``.

    :param float threshold: see :class:`datasketch.MinHashLSH`.
    :param int num_perm: see :class:`datasketch.MinHashLSH`.
    :param weights: see :class:`datasketch.MinHashLSH`.
    :type weights: tuple(float, float)
    :param tuple params: see :class:`datasketch.MinHashLSH`.
    :param dict storage_config: MongoDB (``aiomongo``) or Redis (``aioredis``)
        connection settings. Defaults to MongoDB on localhost.
    :param bool prepickle: Set to False to use raw byte keys. Enable pickling
        only when you trust all writers to the backend.

    For example usage see :ref:`minhash_lsh_async`.

    .. note::
        With ``prepickle=True``, use supported built-in keys. For older
        indexes, see :ref:`lsh_key_compatibility` before upgrading.

    Example of supported storage configuration:

    .. code-block:: python

        MONGO = {"type": "aiomongo", "basename": "base_name_1", "mongo": {"host": "localhost", "port": 27017}}

    .. note::
        * For main functionality of LSH algorithm see :class:`datasketch.MinHashLSH`.
        * For additional information see :ref:`minhash_lsh_at_scale` and :ref:`minhash_lsh_async`
    """

    def __init__(
        self,
        threshold: float = 0.9,
        num_perm: int = 128,
        weights: tuple[float, float] = (0.5, 0.5),
        params: Optional[tuple[int, int]] = None,
        storage_config: Optional[dict] = None,
        prepickle: Optional[bool] = None,
    ):
        if storage_config is None:
            storage_config = {"type": "aiomongo", "mongo": {"host": "localhost", "port": 27017}}
        _reject_fixed_collection(storage_config)
        self._storage_config = storage_config.copy()
        self._storage_config["basename"] = self._storage_config.get("basename", _random_name(_RANDOM_NAME_LENGTH))
        self._basename = self._storage_config["basename"]
        self._batch_size = 10000
        self._threshold = threshold
        self._num_perm = num_perm
        self._weights = weights
        self._params = params
        self.prepickle = _resolve_prepickle(prepickle, storage_config["type"])
        self._require_bytes_keys = not self.prepickle

        if self._threshold > 1.0 or self._threshold < 0.0:
            raise ValueError("threshold must be in [0.0, 1.0]")
        if self._num_perm < 2:
            raise ValueError("Too few permutation functions")
        if any(w < 0.0 or w > 1.0 for w in self._weights):
            raise ValueError("Weight must be in [0.0, 1.0]")
        if sum(self._weights) != 1.0:
            raise ValueError("Weights must sum to 1.0")
        self.h = self._num_perm
        if self._params is not None:
            self.b, self.r = self._params
            if self.b < 1 or self.r < 1:
                raise ValueError("The number of bands and rows in params must be positive")
            if self.b * self.r > self._num_perm:
                raise ValueError("The product of b and r must be less than num_perm")
        else:
            false_positive_weight, false_negative_weight = self._weights
            self.b, self.r = _optimal_param(
                self._threshold, self._num_perm, false_positive_weight, false_negative_weight
            )

        self.hashranges = [(i * self.r, (i + 1) * self.r) for i in range(self.b)]
        self.hashtables = None
        self.keys = None
        # The permutation scheme of the indexed MinHash, learned from the
        # first insert. Note that an index attached to pre-existing external
        # storage re-learns the scheme on its first insert.
        self._minhash_scheme: Optional[str] = None

        self._lock = asyncio.Lock()
        self._initialized = False

    async def __async_init(self):
        async with self._lock:
            if not self._initialized:
                await self.init_storages()
            self._initialized = True
        return self

    def __await__(self):
        return self.__async_init().__await__()

    async def __aenter__(self):
        return await self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_initialized"] = False
        state.pop("_lock")
        state.pop("hashranges")
        state.pop("hashtables")
        state.pop("keys")
        return state

    def __setstate__(self, state):
        state["_lock"] = asyncio.Lock()
        self.__dict__ = state
        self.__init__(
            self._threshold, self._num_perm, self._weights, self._params, self._storage_config, self.prepickle
        )

    @property
    def batch_size(self):
        return self._batch_size

    @batch_size.setter
    def batch_size(self, value):
        if not isinstance(value, Integral) or value < 1:
            raise ValueError("batch_size must be a positive integer")
        if self.keys is not None:
            self.keys.batch_size = value
        else:
            raise AttributeError("AsyncMinHashLSH is not initialized.")

        for t in self.hashtables:
            t.batch_size = value

        self._batch_size = value

    async def _create_storages(self):
        # The caller can still change the nested settings until here.
        _reject_fixed_collection(self._storage_config)
        if self._storage_config["type"] == "aioredis":
            name_ordered = b"".join([self._basename, _KEYS_NAME_SUFFIX])
            fs = (
                async_unordered_storage(
                    config=self._storage_config,
                    name=b"".join([self._basename, _BUCKET_NAME_SUFFIX, bytes([i])]),
                )
                for i in range(self.b)
            )
        else:
            name_ordered = "".join([self._basename.decode("utf-8"), _KEYS_NAME_SUFFIX.decode("utf-8")])
            fs = (
                async_unordered_storage(
                    config=self._storage_config,
                    name="".join([self._basename.decode("utf-8"), _BUCKET_NAME_SUFFIX.decode("utf-8"), str(i)]),
                )
                for i in range(self.b)
            )

        # The key storage comes first, so that its coroutine is always awaited.
        fs = chain((async_ordered_storage(self._storage_config, name=name_ordered),), fs)
        self.keys, *self.hashtables = await _open_storages(fs)

    async def init_storages(self):
        if self.keys is None:
            await self._create_storages()

    async def close(self):
        """Release the storage handles. Finish pending operations before closing.

        Safe to call before initialization or repeatedly. Await the index
        again to reconnect to the same storage.
        """
        async with self._lock:
            hashtables = self.hashtables
            keys = self.keys
            self.hashtables = None
            self.keys = None
            self._initialized = False

            # Try every handle even when one fails or is cancelled.
            async with AsyncExitStack() as cleanup:
                if keys is not None:
                    cleanup.push_async_callback(keys.close)
                for table in reversed(hashtables or []):
                    cleanup.push_async_callback(table.close)

    async def insert(self, key, minhash, check_duplication=True):
        """See :class:`datasketch.MinHashLSH`."""
        await self._insert(key, minhash, check_duplication=check_duplication, buffer=False)

    def insertion_session(self, batch_size=10000):
        """Create an asynchronous context manager for batch insertion.

        Duplicate checks include keys submitted in this session. The session
        keeps their serialized keys in memory until it flushes on close.
        If all writes fail, the session releases that attempt's reservation.
        Partial writes and cancellation can leave data in a backend. Check
        the index before retrying after a storage error.

        :param int batch_size: the size of chunks to use in insert_session mode (default=10000).

        :return: datasketch.aio.lsh.AsyncMinHashLSHInsertionSession

        Example:
            .. code-block:: python

                import asyncio
                from datasketch.aio import AsyncMinHashLSH
                from datasketch import MinHash


                async def main():
                    storage_config = {"type": "aiomongo", "mongo": {"host": "localhost", "port": 27017}}
                    async with AsyncMinHashLSH(
                        storage_config=storage_config, threshold=0.5, num_perm=16, prepickle=True
                    ) as lsh:
                        async with lsh.insertion_session(batch_size=1000) as session:
                            m = MinHash(num_perm=16)
                            m.update(b"data")
                            await session.insert("key", m)


                asyncio.run(main())

        """
        return AsyncMinHashLSHInsertionSession(self, batch_size=batch_size)

    def delete_session(self, batch_size=10000):
        """Create a asynchronous context manager for fast removal of keys
        from index.

        :param int batch_size: the size of chunks to use in delete_session mode (default=10000).

        :return: datasketch.aio.lsh.AsyncMinHashLSHDeleteSession

        Example:
            .. code-block:: python

                import asyncio
                from datasketch.aio import AsyncMinHashLSH
                from datasketch import MinHash


                async def main():
                    storage_config = {"type": "aiomongo", "mongo": {"host": "localhost", "port": 27017}}
                    async with AsyncMinHashLSH(
                        storage_config=storage_config, threshold=0.5, num_perm=16, prepickle=True
                    ) as lsh:
                        # Insert some data first
                        m = MinHash(num_perm=16)
                        m.update(b"data")
                        await lsh.insert("key1", m)

                        # Delete using session
                        async with lsh.delete_session(batch_size=100) as session:
                            await session.remove("key1")


                asyncio.run(main())

        """
        return AsyncMinHashLSHDeleteSession(self, batch_size=batch_size)

    async def _insert(self, key, minhash, check_duplication=True, buffer=False, pending_keys=None):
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

        # `key` is already pickled at this point under prepickle=True; call the
        # storage primitive directly so we don't re-pickle through has_key().
        if check_duplication and await self.keys.has_key(key):
            raise ValueError("The given key already exists")
        # Check before creating any write coroutines. Nothing yields between
        # this check and the reservation below.
        if pending_keys is not None and check_duplication and key in pending_keys:
            raise ValueError("The given key already exists")
        Hs = [self._H(minhash.hashvalues[start:end]) for start, end in self.hashranges]

        fs = chain(
            (self.keys.insert(key, *Hs, buffer=buffer),),
            (hashtable.insert(H, key, buffer=buffer) for H, hashtable in zip(Hs, self.hashtables)),
        )
        if buffer:
            if pending_keys is not None:
                # Unchecked inserts can overlap another attempt for the same key.
                pending_keys[key] = pending_keys.get(key, 0) + 1
            # Let every flush finish. A sibling may have accepted the key even
            # when the first write failed, and can also be flushing other keys.
            results = await asyncio.gather(*fs, return_exceptions=True)
            if pending_keys is not None and all(isinstance(r, Exception) for r in results):
                pending_keys[key] -= 1
                if not pending_keys[key]:
                    del pending_keys[key]
            for result in results:
                if isinstance(result, BaseException):
                    raise result
        else:
            await _gather_or_cancel(fs)

    async def query(self, minhash):
        """See :class:`datasketch.MinHashLSH`."""
        if len(minhash) != self.h:
            raise ValueError("Expecting minhash with length %d, got %d" % (self.h, len(minhash)))
        _check_scheme_consistency(getattr(self, "_minhash_scheme", None), minhash)

        fs = (
            hashtable.get(self._H(minhash.hashvalues[start:end]))
            for (start, end), hashtable in zip(self.hashranges, self.hashtables)
        )
        candidates = frozenset(chain.from_iterable(await _gather_or_cancel(fs)))
        if self.prepickle:
            return [loads_key(key) for key in candidates]
        return list(candidates)

    async def query_many(self, minhashes, batch_size: int = 100):
        """Return one candidate list per input sketch, in input order.

        At most batch_size queries run concurrently. Each query can issue
        one request per band. On failure, stop before starting another batch.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        results = []
        sketches = iter(minhashes)
        while batch := list(islice(sketches, batch_size)):
            results.extend(await _gather_or_cancel(self.query(m) for m in batch))
        return results

    async def has_key(self, key):
        """See :class:`datasketch.MinHashLSH`."""
        if self.prepickle:
            key = dumps_key(key)
        return await self.keys.has_key(key)

    async def remove(self, key):
        """See :class:`datasketch.MinHashLSH`."""
        await self._remove(key, buffer=False)

    async def _remove(self, key, buffer=False):
        if self.prepickle:
            key = dumps_key(key)

        # `key` is already pickled here; call storage primitives directly so
        # the existence check, lookup, and deletes all use the stored form.
        if not await self.keys.has_key(key):
            raise ValueError("The given key does not exist")

        for H, hashtable in zip(await self.keys.get(key), self.hashtables):
            await hashtable.remove_val(H, key, buffer=buffer)
            if not await hashtable.get(H):
                await hashtable.remove(H, buffer=buffer)

        await self.keys.remove(key, buffer=buffer)

    async def clear(self) -> None:
        """Remove this index's buckets and keys so it can be reused.

        Finish write sessions and stop concurrent access first. This operation
        is not atomic. Retry after a failure before using the index again.
        """
        for table in self.hashtables:
            await table._clear()
        await self.keys._clear()
        self._minhash_scheme = None

    async def is_empty(self):
        """See :class:`datasketch.MinHashLSH`."""
        for t in self.hashtables:
            if await t.size() == 0:
                return True
        return False

    @staticmethod
    def _H(hs):
        return bytes(hs.byteswap().data)

    async def _query_b(self, minhash, b):
        if len(minhash) != self.h:
            raise ValueError("Expecting minhash with length %d, got %d" % (self.h, len(minhash)))
        _check_scheme_consistency(getattr(self, "_minhash_scheme", None), minhash)
        if b > len(self.hashtables):
            raise ValueError("b must be less or equal to the number of hash tables")
        fs = []
        for (start, end), hashtable in zip(self.hashranges[:b], self.hashtables[:b]):
            H = self._H(minhash.hashvalues[start:end])
            if await hashtable.has_key(H):
                fs.append(hashtable.get(H))
        candidates = set(chain.from_iterable(await asyncio.gather(*fs)))
        if self.prepickle:
            return {loads_key(key) for key in candidates}
        return candidates

    async def count(self) -> int:
        """Return the number of stored key records, excluding pending writes."""
        return await self.keys.size()

    async def get_counts(self):
        """See :class:`datasketch.MinHashLSH`."""
        fs = (hashtable.itemcounts() for hashtable in self.hashtables)
        return await asyncio.gather(*fs)

    async def get_subset_counts(self, *keys):
        """See :class:`datasketch.MinHashLSH`."""
        # Keys in storage are pickled when prepickle is enabled, so we have to
        # pickle the query keys to match the stored representation.
        if self.prepickle:
            keys = tuple(dumps_key(key) for key in keys)
        key_set = list(set(keys))
        hashtables = [unordered_storage({"type": "dict"}) for _ in range(self.b)]
        Hss = await self.keys.getmany(*key_set)
        for key, Hs in zip(key_set, Hss):
            for H, hashtable in zip(Hs, hashtables):
                hashtable.insert(H, key)
        return [hashtable.itemcounts() for hashtable in hashtables]


class AsyncMinHashLSHInsertionSession:
    """Context manager for batch insertion."""

    def __init__(self, lsh: AsyncMinHashLSH, batch_size: int):
        self.lsh = lsh
        self.lsh.batch_size = batch_size
        self._pending_keys = {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

    async def close(self):
        fs = chain((self.lsh.keys.empty_buffer(),), (hashtable.empty_buffer() for hashtable in self.lsh.hashtables))
        await asyncio.gather(*fs)
        self._pending_keys.clear()

    async def insert(self, key, minhash, check_duplication=True):
        """See :class:`datasketch.MinHashLSH`."""
        await self.lsh._insert(
            key, minhash, check_duplication=check_duplication, buffer=True, pending_keys=self._pending_keys
        )


class AsyncMinHashLSHDeleteSession:
    """Context manager for batch removal of keys."""

    def __init__(self, lsh: AsyncMinHashLSH, batch_size: int):
        self.lsh = lsh
        self.lsh.batch_size = batch_size

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

    async def close(self):
        fs = chain((self.lsh.keys.empty_buffer(),), (hashtable.empty_buffer() for hashtable in self.lsh.hashtables))
        await asyncio.gather(*fs)

    async def remove(self, key):
        """Remove key from LSH index."""
        await self.lsh._remove(key, buffer=True)

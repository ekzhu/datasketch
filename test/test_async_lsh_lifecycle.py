import asyncio
import unittest
from unittest.mock import AsyncMock, Mock, patch

from datasketch import MinHash
from datasketch.aio import AsyncMinHashLSH


class _FakeAsyncStorage:
    def __init__(self, name):
        self.name = name
        self.closed = False
        self.close_calls = 0

    async def close(self):
        self.closed = True
        self.close_calls += 1


class TestAsyncMinHashLSHLifecycle(unittest.IsolatedAsyncioTestCase):
    async def test_clear_can_retry_after_bucket_failure(self):
        lsh = AsyncMinHashLSH(params=(2, 4))
        first, second, keys = (Mock(_clear=AsyncMock()) for _ in range(3))
        lsh.hashtables = [first, second]
        lsh.keys = keys
        lsh._minhash_scheme = "affine32"
        lsh._minhash_hashfunc = ("sha1_hash32", None)
        second._clear.side_effect = OSError("interrupted")
        with self.assertRaises(OSError):
            await lsh.clear()
        keys._clear.assert_not_awaited()
        self.assertEqual(lsh._minhash_scheme, "affine32")
        self.assertEqual(lsh._minhash_hashfunc, ("sha1_hash32", None))

        second._clear.side_effect = None
        await lsh.clear()
        self.assertEqual(first._clear.await_count, 2)
        keys._clear.assert_awaited_once_with()
        self.assertIsNone(lsh._minhash_scheme)
        self.assertIsNone(lsh._minhash_hashfunc)

    async def test_failed_close_still_releases_other_handles(self):
        for error in (OSError, asyncio.CancelledError):
            with self.subTest(error=error):
                lsh = AsyncMinHashLSH(params=(2, 4))
                first, second, keys = (Mock(close=AsyncMock()) for _ in range(3))
                lsh.hashtables = [first, second]
                lsh.keys = keys
                first.close.side_effect = error
                with self.assertRaises(error):
                    await lsh.close()
                await lsh.close()
                for handle in (first, second, keys):
                    handle.close.assert_awaited_once()

    async def test_failed_insert_drains_other_writes(self):
        lsh = AsyncMinHashLSH(num_perm=8, params=(2, 4))
        started, release = asyncio.Event(), asyncio.Event()
        written = []

        async def failing_insert(H, key, buffer):
            await started.wait()
            raise OSError("bucket write failed")

        async def paused_insert(H, key, buffer):
            started.set()
            await release.wait()
            written.append(key)

        lsh.hashtables = [Mock(insert=failing_insert), Mock(insert=paused_insert)]
        lsh.keys = Mock(has_key=AsyncMock(return_value=False), insert=AsyncMock())
        async with asyncio.timeout(5):
            with self.assertRaisesRegex(OSError, "bucket write failed"):
                await lsh.insert(b"key", MinHash(num_perm=8))
        # The paused write must be over, so that it cannot follow a clear().
        release.set()
        for _ in range(3):
            await asyncio.sleep(0)
        self.assertEqual(written, [])

    async def test_count_uses_key_storage_only(self):
        lsh = AsyncMinHashLSH(params=(2, 4))
        lsh.keys = Mock(size=AsyncMock(return_value=9))
        self.assertEqual(await lsh.count(), 9)
        lsh.keys.size.assert_awaited_once_with()

    async def test_close_before_init_is_safe(self):
        lsh = AsyncMinHashLSH(
            threshold=0.5,
            num_perm=16,
            storage_config={"type": "aioredis", "basename": b"test_close_uninit"},
        )
        await lsh.close()
        await lsh.close()
        self.assertIsNone(lsh.hashtables)
        self.assertIsNone(lsh.keys)
        self.assertFalse(lsh._initialized)

    async def test_redis_index_with_many_bands(self):
        async def fake_storage(config, name=None):
            return _FakeAsyncStorage(name)

        # The debug mode of the test loop makes 65537 tasks slow.
        asyncio.get_running_loop().set_debug(False)
        # The last band of each index is the first that needs one more byte.
        for num_bands in (257, 65537):
            lsh = AsyncMinHashLSH(
                num_perm=num_bands,
                params=(num_bands, 1),
                storage_config={"type": "aioredis", "basename": b"many_bands"},
            )
            with (
                self.subTest(num_bands=num_bands),
                patch("datasketch.aio.lsh.async_unordered_storage", new=fake_storage),
                patch("datasketch.aio.lsh.async_ordered_storage", new=fake_storage),
            ):
                async with lsh:
                    names = [table.name for table in lsh.hashtables]
                self.assertEqual(len(set(names)), num_bands)
                # Existing indexes use one-byte suffixes, so these names must not change.
                self.assertEqual(names[:256], [b"many_bands_bucket_" + bytes([i]) for i in range(256)])

    async def test_sessions_reject_invalid_batch_size(self):
        lsh = AsyncMinHashLSH(params=(2, 4))
        storages = [Mock(batch_size=7) for _ in range(3)]
        *lsh.hashtables, lsh.keys = storages
        default = lsh.batch_size
        for session in (lsh.insertion_session, lsh.delete_session):
            for size in (0, -1, 1.5, float("nan")):
                with self.subTest(session=session.__name__, size=size):
                    with self.assertRaisesRegex(ValueError, "batch_size must be a positive integer"):
                        session(batch_size=size)
                    self.assertEqual(lsh.batch_size, default)
                    self.assertEqual([storage.batch_size for storage in storages], [7, 7, 7])
            session(batch_size=1)
            self.assertEqual([storage.batch_size for storage in storages], [1, 1, 1])
            lsh.batch_size = default
            for storage in storages:
                storage.batch_size = 7

    async def test_failed_setup_closes_opened_storages(self):
        lsh = AsyncMinHashLSH(
            num_perm=3,
            params=(3, 1),
            storage_config={"type": "aioredis", "basename": b"test_setup"},
        )
        opened = []

        async def fake_open(config, name=None):
            opened.append(_FakeAsyncStorage(name))
            return opened[-1]

        def fail_on_last_band(config, name=None):
            # Raise while the coroutines are created, before any of them runs.
            if name.endswith(b"_bucket_\x02"):
                raise ValueError("last band failed")
            return fake_open(config, name)

        with (
            patch("datasketch.aio.lsh.async_unordered_storage", new=fail_on_last_band),
            patch("datasketch.aio.lsh.async_ordered_storage", side_effect=fake_open),
            self.assertRaisesRegex(ValueError, "last band failed"),
        ):
            await lsh
        # Nothing may open after the failure either.
        await asyncio.sleep(0)
        self.assertTrue(all(storage.closed for storage in opened))
        self.assertIsNone(lsh.keys)

    async def test_reenter_after_close_creates_fresh_handles_for_same_index(self):
        created_unordered = []
        created_ordered = []

        async def fake_unordered(config, name=None):
            handle = _FakeAsyncStorage(name)
            created_unordered.append(handle)
            return handle

        async def fake_ordered(config, name=None):
            handle = _FakeAsyncStorage(name)
            created_ordered.append(handle)
            return handle

        lsh = AsyncMinHashLSH(
            threshold=0.5,
            num_perm=16,
            storage_config={"type": "aioredis", "basename": b"test_reopen_idx"},
        )

        with (
            patch("datasketch.aio.lsh.async_unordered_storage", side_effect=fake_unordered),
            patch("datasketch.aio.lsh.async_ordered_storage", side_effect=fake_ordered),
        ):
            async with lsh:
                first_hashtables = list(lsh.hashtables)
                first_keys = lsh.keys
                self.assertTrue(lsh._initialized)
                self.assertFalse(first_keys.closed)
                self.assertTrue(all(not h.closed for h in first_hashtables))

            # Exiting closes every handle and clears references so repeat close is a no-op.
            self.assertTrue(first_keys.closed)
            self.assertTrue(all(h.closed for h in first_hashtables))
            self.assertIsNone(lsh.hashtables)
            self.assertIsNone(lsh.keys)
            self.assertFalse(lsh._initialized)

            await lsh.close()
            self.assertEqual(first_keys.close_calls, 1)
            self.assertTrue(all(h.close_calls == 1 for h in first_hashtables))

            # Re-entering creates fresh handles for the same index names.
            async with lsh:
                second_hashtables = list(lsh.hashtables)
                second_keys = lsh.keys
                self.assertTrue(lsh._initialized)
                self.assertIsNot(second_keys, first_keys)
                self.assertEqual(second_keys.name, first_keys.name)
                self.assertFalse(second_keys.closed)
                self.assertEqual(len(second_hashtables), len(first_hashtables))
                for old, new in zip(first_hashtables, second_hashtables):
                    self.assertIsNot(new, old)
                    self.assertEqual(new.name, old.name)
                    self.assertFalse(new.closed)

            self.assertTrue(second_keys.closed)
            self.assertTrue(all(h.closed for h in second_hashtables))
            self.assertEqual(len(created_ordered), 2)
            self.assertEqual(len(created_unordered), 2 * lsh.b)

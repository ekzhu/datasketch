import base64
import io
import os
import pickle
import unittest
from unittest.mock import AsyncMock, Mock, patch

import mockredis
import numpy as np

from datasketch.aio import AsyncMinHashLSH
from datasketch.key_serialization import _RestrictedUnpickler, dumps_key, loads_key
from datasketch.lsh import MinHashLSH, _false_positive_probability
from datasketch.minhash import MinHash
from datasketch.storage import ordered_storage, unordered_storage
from datasketch.weighted_minhash import WeightedMinHashGenerator

DO_TEST_REDIS = os.environ.get("DO_TEST_REDIS") == "true"
backend_payload_executed = False


def execute_backend_payload():
    global backend_payload_executed
    backend_payload_executed = True
    return "compromised"


class UnsafeKey:
    def __reduce__(self):
        return execute_backend_payload, ()

# Pickled with version 2.1.0: x holds key "a" (sketch of b"a"), y holds keys "a" and "b" (sketch of b"b").
# After x.merge(y), index.merge(x) stored both sketches of "a", but only the buckets of the first one.
MERGED_INDEX_2_1_0 = (
    b"gASVIgIAAAAAAACMDmRhdGFza2V0Y2gubHNolIwKTWluSGFzaExTSJSTlCmBlH2UKIwMX2J1ZmZlcl9zaXpllE1Qw4wBaJRLBIwBYpRLAowBcpRL"
    b"AowJcHJlcGlja2xllImME19yZXF1aXJlX2J5dGVzX2tleXOUiYwIaGFzaGZ1bmOUTowCX0iUjAhidWlsdGluc5SMB2dldGF0dHKUk5RoA4wJX2J5"
    b"dGVzd2FwlIaUUpSMCmhhc2h0YWJsZXOUXZQojBJkYXRhc2tldGNoLnN0b3JhZ2WUjA5EaWN0U2V0U3RvcmFnZZSTlCmBlH2UjAVfZGljdJSMC2Nv"
    b"bGxlY3Rpb25zlIwLZGVmYXVsdGRpY3SUk5SMCGJ1aWx0aW5zlIwDc2V0lJOUhZRSlChDCJWJVqB+w/rOlI+UKIwBYZSQQwhY3POfIH6+qZSPlCho"
    b"B5B1c2JoFymBlH2UaBpoHWgghZRSlChDCAq4klZodKB4lI+UKGglkEMIXDXxq2qZZmWUj5QoaAeQdXNiZYwKaGFzaHJhbmdlc5RdlChLAEsChpRL"
    b"AksEhpRljARrZXlzlGgVjA9EaWN0TGlzdFN0b3JhZ2WUk5QpgZR9lGgaaB1oHowEbGlzdJSTlIWUUpQoaCVdlChoI2gsQwhY3POfIH6+qZRDCFw1"
    b"8atqmWZllGVoB12UKGgmaC5ldXNijA9fbWluaGFzaF9zY2hlbWWUjAhhZmZpbmUzMpR1Yi4="
)

# Pickled with version 1.7.0: MinHashLSH(num_perm=4, params=(2, 2)) with key "a" (sketch of b"a").
INDEX_1_7_0 = (
    b"gASVuQEAAAAAAACMDmRhdGFza2V0Y2gubHNolIwKTWluSGFzaExTSJSTlCmBlH2UKIwMX2J1ZmZlcl9zaXpllE1Qw4wBaJRLBIwBYpRLAowBcpRLAowJ"
    b"cHJlcGlja2xllImMCGhhc2hmdW5jlE6MAl9IlIwIYnVpbHRpbnOUjAdnZXRhdHRylJOUaAOMCV9ieXRlc3dhcJSGlFKUjApoYXNodGFibGVzlF2UKIwS"
    b"ZGF0YXNrZXRjaC5zdG9yYWdllIwORGljdFNldFN0b3JhZ2WUk5QpgZR9lIwFX2RpY3SUjAtjb2xsZWN0aW9uc5SMC2RlZmF1bHRkaWN0lJOUjAhidWls"
    b"dGluc5SMA3NldJSTlIWUUpRDEAAAAAARvUPTAAAAAIiBnsKUj5QojAFhlJBzc2JoFimBlH2UaBloHGgfhZRSlEMQAAAAAHgFXo0AAAAAda/LsZSPlCho"
    b"JJBzc2JljApoYXNocmFuZ2VzlF2UKEsASwKGlEsCSwSGlGWMBGtleXOUaBSMD0RpY3RMaXN0U3RvcmFnZZSTlCmBlH2UaBloHGgdjARsaXN0lJOUhZRS"
    b"lGgkXZQoaCJoKWVzc2J1Yi4="
)


def fake_redis(**kwargs):
    redis = mockredis.mock_redis_client(**kwargs)
    redis.connection_pool = None
    redis.response_callbacks = None
    return redis


def first_band_hash(data):
    return data


def second_band_hash(data):
    return data[::-1]


class TestMinHashLSH(unittest.TestCase):
    def test_init_rejects_nonpositive_rows(self):
        for params in [(2, 0), (2, -1), (8, -1)]:
            with self.subTest(params=params), self.assertRaisesRegex(ValueError, "rows"):
                MinHashLSH(num_perm=16, params=params)

    def test_buffer_size_and_sessions_reject_invalid_values(self):
        lsh = MinHashLSH(num_perm=16, params=(2, 4))
        storages = [lsh.keys, *lsh.hashtables]
        default = lsh.buffer_size
        for storage in storages:
            storage.buffer_size = 7

        invalid_sizes = (0, -1, 1.5, float("nan"), float("inf"), True, False, "10", None)
        for size in invalid_sizes:
            with self.subTest(target="setter", size=size):
                with self.assertRaisesRegex(ValueError, "buffer_size must be a positive integer"):
                    lsh.buffer_size = size
                self.assertEqual(lsh.buffer_size, default)
                self.assertEqual([storage.buffer_size for storage in storages], [7, 7, 7])
            for session in (lsh.insertion_session, lsh.deletion_session):
                with self.subTest(target=session.__name__, size=size):
                    with self.assertRaisesRegex(ValueError, "buffer_size must be a positive integer"):
                        session(buffer_size=size)
                    self.assertEqual(lsh.buffer_size, default)
                    self.assertEqual([storage.buffer_size for storage in storages], [7, 7, 7])

        for valid_size in (1, np.int64(12)):
            with self.subTest(valid_size=valid_size):
                with lsh.insertion_session(buffer_size=valid_size):
                    self.assertEqual(lsh.buffer_size, int(valid_size))
                    self.assertIs(type(lsh.buffer_size), int)
                    self.assertEqual([storage.buffer_size for storage in storages], [int(valid_size)] * 3)
                    self.assertTrue(all(type(storage.buffer_size) is int for storage in storages))
                with lsh.deletion_session(buffer_size=valid_size):
                    self.assertEqual(lsh.buffer_size, int(valid_size))
                    self.assertIs(type(lsh.buffer_size), int)
                    self.assertEqual([storage.buffer_size for storage in storages], [int(valid_size)] * 3)

    def test_init(self):
        lsh = MinHashLSH(threshold=0.8)
        self.assertTrue(lsh.is_empty())
        b1, r1 = lsh.b, lsh.r
        lsh = MinHashLSH(threshold=0.8, weights=(0.2, 0.8))
        b2, r2 = lsh.b, lsh.r
        self.assertTrue(b1 < b2)
        self.assertTrue(r1 > r2)

    def test_min_recall_bounds_recall_at_threshold(self):
        for threshold in (0.3, 0.5, 0.7, 0.9):
            false_positives = []
            for min_recall in (0.8, 0.9, 0.95, 0.99):
                with self.subTest(threshold=threshold, min_recall=min_recall):
                    lsh = MinHashLSH(threshold=threshold, num_perm=128, min_recall=min_recall)
                    self.assertLessEqual(lsh.b * lsh.r, 128)
                    self.assertGreaterEqual(1 - (1 - threshold**lsh.r) ** lsh.b, min_recall)
                    false_positives.append(_false_positive_probability(threshold, lsh.b, lsh.r))
            self.assertEqual(false_positives, sorted(false_positives))

    def test_min_recall_picks_fewest_false_positives(self):
        threshold, num_perm, min_recall = 0.6, 32, 0.9
        candidates = [
            (_false_positive_probability(threshold, b, r), b, r)
            for b in range(2, num_perm + 1)
            for r in range(1, num_perm // b + 1)
            if 1 - (1 - threshold**r) ** b >= min_recall
        ]
        lsh = MinHashLSH(threshold=threshold, num_perm=num_perm, min_recall=min_recall)
        self.assertEqual((lsh.b, lsh.r), min(candidates)[1:])

    def test_min_recall_at_exact_boundary(self):
        # The recall of (2, 1) is 1 - (1 - threshold)**2.
        for threshold, recall in ((0.1, 0.19), (0.15, 0.2775), (0.5, 0.75), (0.9, 0.99)):
            with self.subTest(threshold=threshold):
                lsh = MinHashLSH(threshold=threshold, num_perm=2, min_recall=recall)
                self.assertEqual((lsh.b, lsh.r), (2, 1))
                with self.assertRaisesRegex(ValueError, "cannot be reached"):
                    MinHashLSH(threshold=threshold, num_perm=2, min_recall=recall + 1e-14)

    def test_min_recall_at_exact_boundary_with_more_bands(self):
        for threshold, num_perm, recall in ((0.031, 3, 0.090146791), (0.043, 5, 0.197288123003443)):
            with self.subTest(threshold=threshold):
                lsh = MinHashLSH(threshold=threshold, num_perm=num_perm, min_recall=recall)
                self.assertEqual((lsh.b, lsh.r), (num_perm, 1))

    def test_min_recall_just_above_boundary_with_many_rows(self):
        # (2, 256) reaches 0.59951322417106.
        lsh = MinHashLSH(threshold=0.99609375, num_perm=512, min_recall=0.5995132241710768)
        self.assertEqual((lsh.b, lsh.r), (2, 255))

    def test_min_recall_at_threshold_one(self):
        # Every (b, r) returns an identical set, so the most selective one is picked.
        lsh = MinHashLSH(threshold=1.0, num_perm=8, min_recall=0.99)
        self.assertEqual((lsh.b, lsh.r), (2, 4))

    def test_min_recall_at_tiny_threshold(self):
        lsh = MinHashLSH(threshold=1e-20, num_perm=16, min_recall=9.5e-20)
        self.assertEqual((lsh.b, lsh.r), (10, 1))

    def test_min_recall_finds_similar_sets_missed_by_default(self):
        # 97 of 103 distinct items are shared, a Jaccard similarity of 0.94.
        default = MinHashLSH(threshold=0.9)
        recall = MinHashLSH(threshold=0.9, min_recall=0.95)
        found_default = found_recall = 0
        for i in range(200):
            shared = [f"{i}-{j}".encode() for j in range(97)]
            value, query = MinHash(), MinHash()
            value.update_batch([*shared, *(f"{i}-v{j}".encode() for j in range(3))])
            query.update_batch([*shared, *(f"{i}-q{j}".encode() for j in range(3))])
            default.insert(i, value)
            recall.insert(i, value)
            found_default += i in default.query(query)
            found_recall += i in recall.query(query)
        self.assertLess(found_default, 170)
        self.assertGreaterEqual(found_recall, 190)

    def test_min_recall_rejects_invalid_values(self):
        for min_recall in (0.0, 1.0, -0.1, 1.1, float("nan")):
            with self.subTest(min_recall=min_recall), self.assertRaisesRegex(ValueError, r"in \(0\.0, 1\.0\)"):
                MinHashLSH(threshold=0.5, min_recall=min_recall)
        with self.assertRaisesRegex(ValueError, "cannot be used together"):
            MinHashLSH(params=(16, 8), min_recall=0.9)
        for threshold, num_perm in [(0.0, 128), (0.1, 16)]:
            with self.subTest(threshold=threshold), self.assertRaisesRegex(ValueError, "cannot be reached"):
                MinHashLSH(threshold=threshold, num_perm=num_perm, min_recall=0.95)

    def test__H(self):
        """Check _H output consistent bytes length given
        the same concatenated hash value size.
        """
        for _l in range(2, 128 + 1, 16):
            lsh = MinHashLSH(num_perm=128)
            m = MinHash()
            m.update(b"abcdefg")
            m.update(b"1234567")
            lsh.insert("m", m)
            sizes = [len(H) for ht in lsh.hashtables for H in ht]
            self.assertTrue(all(sizes[0] == s for s in sizes))

    def test_unpacking(self):
        for b in range(2, 1024 + 1):
            lsh = MinHashLSH(num_perm=b * 4, params=(b, 4))
            m = MinHash(num_perm=b * 4)
            m.update(b"abcdefg")
            m.update(b"1234567")
            lsh.insert("m", m)
            sizes = [len(H) for ht in lsh.hashtables for H in ht]
            self.assertTrue(all(sizes[0] == s for s in sizes))

    def test_insert(self):
        lsh = MinHashLSH(threshold=0.5, num_perm=16)
        m1 = MinHash(16)
        m1.update(b"a")
        m2 = MinHash(16)
        m2.update(b"b")
        lsh.insert("a", m1)
        lsh.insert("b", m2)
        for t in lsh.hashtables:
            self.assertTrue(len(t) >= 1)
            items = []
            for H in t:
                items.extend(t[H])
            self.assertTrue("a" in items)
            self.assertTrue("b" in items)
        self.assertTrue("a" in lsh)
        self.assertTrue("b" in lsh)
        for i, H in enumerate(lsh.keys["a"]):
            self.assertTrue("a" in lsh.hashtables[i][H])

        m3 = MinHash(18)
        self.assertRaises(ValueError, lsh.insert, "c", m3)

    def test_query(self):
        lsh = MinHashLSH(threshold=0.5, num_perm=16)
        m1 = MinHash(16)
        m1.update(b"a")
        m2 = MinHash(16)
        m2.update(b"b")
        lsh.insert("a", m1)
        lsh.insert("b", m2)
        result = lsh.query(m1)
        self.assertTrue("a" in result)
        result = lsh.query(m2)
        self.assertTrue("b" in result)

        m3 = MinHash(18)
        self.assertRaises(ValueError, lsh.query, m3)

    def test_prepickle_round_trips_primitive_builtin_keys(self):
        lsh = MinHashLSH(threshold=0.5, num_perm=16, prepickle=True)
        minhash = MinHash(16)
        minhash.update(b"value")
        keys = ["string", 42, b"bytes", ("tuple", 3), frozenset({"set", 4}), None]
        for key in keys:
            lsh.insert(key, minhash)

        self.assertEqual(set(lsh.query(minhash)), set(keys))

    def test_prepickle_rejects_custom_key_types_before_insert(self):
        global backend_payload_executed
        backend_payload_executed = False
        lsh = MinHashLSH(threshold=0.5, num_perm=16, prepickle=True)
        minhash = MinHash(16)
        minhash.update(b"value")

        with self.assertRaisesRegex(TypeError, "primitive built-in types"):
            lsh.insert(UnsafeKey(), minhash)

        self.assertFalse(backend_payload_executed)
        self.assertEqual(len(lsh.keys), 0)

    def test_query_rejects_executable_pickle_from_backend(self):
        global backend_payload_executed
        backend_payload_executed = False
        lsh = MinHashLSH(threshold=0.5, num_perm=16, prepickle=True)
        minhash = MinHash(16)
        minhash.update(b"value")
        lsh.insert("safe", minhash)

        start, end = lsh.hashranges[0]
        band_hash = lsh._H(minhash.hashvalues[start:end])
        lsh.hashtables[0].insert(band_hash, pickle.dumps(UnsafeKey()))

        with self.assertRaisesRegex(pickle.UnpicklingError, "forbidden"):
            lsh.query(minhash)
        lsh.add_to_query_buffer(minhash)
        with self.assertRaisesRegex(pickle.UnpicklingError, "forbidden"):
            lsh.collect_query_buffer()
        with self.assertRaisesRegex(pickle.UnpicklingError, "forbidden"):
            lsh._query_b(minhash, lsh.b)
        self.assertFalse(backend_payload_executed)

    def test_backend_key_requires_one_complete_value(self):
        payload = pickle.dumps(("doc", 42))
        for invalid in (payload[:-1], payload + pickle.dumps("extra"), payload + b"extra", b""):
            with self.subTest(invalid=invalid), self.assertRaises(pickle.UnpicklingError):
                loads_key(invalid)
        with self.assertRaisesRegex(pickle.UnpicklingError, "expected bytes"):
            loads_key(memoryview(payload))

    def test_backend_key_large_memo_and_binary_values(self):
        shared = tuple(str(i) for i in range(300))
        key = (shared, shared[-1], 2**2100, 65536, 256, -1, False, (1,), (1, 2, 3))
        for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
            with self.subTest(protocol=protocol):
                self.assertEqual(loads_key(pickle.dumps(key, protocol)), key)
        self.assertEqual(loads_key(dumps_key(b"x" * 65536)), b"x" * 65536)

    def test_restricted_key_loader_defensive_errors(self):
        unpickler = _RestrictedUnpickler(io.BytesIO(b""))
        with self.assertRaisesRegex(pickle.UnpicklingError, "builtins.str"):
            unpickler.find_class("builtins", "str")
        with self.assertRaisesRegex(pickle.UnpicklingError, "persistent IDs"):
            unpickler.persistent_load("backend-reference")

        with self.assertRaisesRegex(pickle.UnpicklingError, "invalid serialized"):
            loads_key(b"not a pickle")
        with self.assertRaisesRegex(pickle.UnpicklingError, "forbidden"):
            loads_key(pickle.dumps(["list"]))
        with self.assertRaisesRegex(TypeError, "must be hashable"):
            dumps_key(["list"])

    def test_restricted_key_loader_protocol_compatibility(self):
        keys = [
            (None, 0),
            (True, 0),
            (2**80, 0),
            (3.5, 0),
            ("résumé", 0),
            (("tuple", 3), 0),
            (b"", 3),
            (b"bytes", 3),
            (("tuple", b"bytes"), 3),
            (frozenset(), 4),
            (frozenset({"set", 4}), 4),
            (("tuple", frozenset({b"bytes"})), 4),
        ]
        for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
            for key, minimum_protocol in keys:
                with self.subTest(protocol=protocol, key=key):
                    payload = pickle.dumps(key, protocol=protocol)
                    if protocol < minimum_protocol:
                        with self.assertRaisesRegex(pickle.UnpicklingError, "forbidden"):
                            loads_key(payload)
                    else:
                        self.assertEqual(loads_key(payload), key)

    def test_prepickle_rejects_structurally_unhashable_tuple(self):
        key = ([],)
        with self.assertRaisesRegex(TypeError, "must be hashable"):
            dumps_key(key)
        with self.assertRaisesRegex(pickle.UnpicklingError, "forbidden"):
            loads_key(pickle.dumps(key))

    def test_get_subset_counts_with_prepickled_key(self):
        lsh = MinHashLSH(threshold=0.5, num_perm=16, prepickle=True)
        minhash = MinHash(16)
        minhash.update(b"value")
        lsh.insert("safe", minhash)

        self.assertEqual(lsh.get_subset_counts("safe"), lsh.get_counts())

    def test_query_buffer(self):
        lsh = MinHashLSH(threshold=0.5, num_perm=16)
        m1 = MinHash(16)
        m1.update(b"a")
        m2 = MinHash(16)
        m2.update(b"b")
        lsh.insert("a", m1)
        lsh.insert("b", m2)
        lsh.add_to_query_buffer(m1)
        result = lsh.collect_query_buffer()
        self.assertTrue("a" in result)
        lsh.add_to_query_buffer(m2)
        result = lsh.collect_query_buffer()
        self.assertTrue("b" in result)
        m3 = MinHash(18)
        self.assertRaises(ValueError, lsh.add_to_query_buffer, m3)

    def test_query_buffer_matches_query_candidates(self):
        lsh = MinHashLSH(threshold=0.5, num_perm=32)
        docs = []
        for tokens in ([b"a", b"b", b"c"], [b"a", b"b", b"d"], [b"x", b"y", b"z"]):
            minhash = MinHash(num_perm=32)
            for token in tokens:
                minhash.update(token)
            docs.append(minhash)
        for key, minhash in enumerate(docs):
            lsh.insert(key, minhash)

        lsh.add_to_query_buffer(docs[0])
        buffered_result = set(lsh.collect_query_buffer())
        direct_result = set(lsh.query(docs[0]))

        self.assertEqual(buffered_result, direct_result)
        self.assertEqual(buffered_result, {0, 1})

    def test_remove(self):
        lsh = MinHashLSH(threshold=0.5, num_perm=16)
        m1 = MinHash(16)
        m1.update(b"a")
        m2 = MinHash(16)
        m2.update(b"b")
        lsh.insert("a", m1)
        lsh.insert("b", m2)

        lsh.remove("a")
        self.assertTrue("a" not in lsh.keys)
        for table in lsh.hashtables:
            for H in table:
                self.assertGreater(len(table[H]), 0)
                self.assertTrue("a" not in table[H])

        self.assertRaises(ValueError, lsh.remove, "c")

    def test_pickle(self):
        lsh = MinHashLSH(threshold=0.5, num_perm=16)
        m1 = MinHash(16)
        m1.update(b"a")
        m2 = MinHash(16)
        m2.update(b"b")
        lsh.insert("a", m1)
        lsh.insert("b", m2)
        lsh2 = pickle.loads(pickle.dumps(lsh))
        result = lsh2.query(m1)
        self.assertTrue("a" in result)
        result = lsh2.query(m2)
        self.assertTrue("b" in result)

    def test_redis_explicit_false_returns_raw_keys(self):
        with patch("redis.Redis", fake_redis):
            lsh = MinHashLSH(
                num_perm=16,
                params=(4, 4),
                prepickle=False,
                storage_config={"type": "redis", "redis": {"host": "localhost", "port": 6379}},
            )
            signature = MinHash(16)
            key = pickle.dumps("ordinary legacy key")
            with self.assertRaisesRegex(TypeError, "bytes keys"):
                lsh.insert("string key", signature)
            lsh.insert(key, signature)

            with patch("pickle.loads") as loads:
                self.assertEqual(lsh.query(signature), [key])
                lsh.add_to_query_buffer(signature)
                self.assertEqual(lsh.collect_query_buffer(), [key])
                self.assertEqual(lsh._query_b(signature, lsh.b), {key})
                loads.assert_not_called()

    @staticmethod
    def _repickle_as_old(lsh):
        # Unpickling restores __dict__ without __init__, so an index pickled
        # before 1.8.0 has no _require_bytes_keys attribute.
        lsh.__dict__.pop("_require_bytes_keys", None)
        return pickle.loads(pickle.dumps(lsh))

    def test_index_pickled_with_1_7_0(self):
        legacy_a, legacy_b = MinHash.bulk([[b"a"], [b"b"]], num_perm=4, scheme="legacy")
        affine = MinHash(4)
        affine.update(b"c")

        old = pickle.loads(base64.b64decode(INDEX_1_7_0))
        self.assertEqual(old.query(legacy_a), ["a"])
        # The first insert must not change the scheme of the index.
        self.assertRaises(ValueError, old.insert, "c", affine)
        self.assertRaises(ValueError, old.query, affine)
        self.assertNotIn("c", old)
        old.insert("b", legacy_b)
        self.assertEqual(old.query(legacy_a), ["a"])
        self.assertEqual(old.query(legacy_b), ["b"])

        old.clear()
        old.insert("c", affine)
        self.assertEqual(old.query(affine), ["c"])

    def test_merge_index_pickled_with_1_7_0(self):
        legacy = MinHash(4, scheme="legacy")
        legacy.update(b"a")
        affine = MinHash(4)
        affine.update(b"c")
        new = MinHashLSH(num_perm=4, params=(2, 2))
        new.insert("c", affine)

        old = pickle.loads(base64.b64decode(INDEX_1_7_0))
        self.assertRaises(ValueError, old.merge, new)
        self.assertRaises(ValueError, new.merge, old)
        self.assertEqual(list(old.keys), ["a"])
        self.assertEqual(list(new.keys), ["c"])

        # An empty index takes over the scheme of the old one.
        empty = MinHashLSH(num_perm=4, params=(2, 2))
        empty.merge(old)
        self.assertEqual(empty.query(legacy), ["a"])
        self.assertRaises(ValueError, empty.insert, "c", affine)

    def test_empty_index_pickled_before_schemes_accepts_any_scheme(self):
        lsh = MinHashLSH(num_perm=4, params=(2, 2))
        del lsh._minhash_scheme
        for scheme in ("affine32", "legacy"):
            old = pickle.loads(pickle.dumps(lsh))
            m = MinHash(4, scheme=scheme)
            m.update(b"a")
            old.insert("a", m)
            self.assertEqual(old.query(m), ["a"])

    def test_redis_index_pickled_before_bytes_keys_check_still_works(self):
        config = {"type": "redis", "redis": {"host": "localhost", "port": 6379}}
        m = MinHash(16)
        m.update(b"a")
        with patch("redis.Redis", fake_redis):
            old = self._repickle_as_old(MinHashLSH(threshold=0.5, num_perm=16, storage_config=config, prepickle=True))
            old.insert("a", m)
            self.assertEqual(old.query(m), ["a"])
            # Without pickled keys, only bytes keys are accepted, as in a new index.
            old = self._repickle_as_old(MinHashLSH(threshold=0.5, num_perm=16, storage_config=config, prepickle=False))
            self.assertRaises(TypeError, old.insert, "a", m)
            old.insert(b"a", m)
            self.assertEqual(old.query(m), [b"a"])

    def test_insert_redis(self):
        with patch("redis.Redis", fake_redis):
            lsh = MinHashLSH(
                threshold=0.5,
                num_perm=16,
                prepickle=True,
                storage_config={"type": "redis", "redis": {"host": "localhost", "port": 6379}},
            )
            m1 = MinHash(16)
            m1.update(b"a")
            m2 = MinHash(16)
            m2.update(b"b")
            lsh.insert("a", m1)
            lsh.insert("b", m2)
            for t in lsh.hashtables:
                self.assertTrue(len(t) >= 1)
                items = []
                for H in t:
                    items.extend(t[H])
                self.assertTrue(pickle.dumps("a") in items)
                self.assertTrue(pickle.dumps("b") in items)
            self.assertTrue("a" in lsh)
            self.assertTrue("b" in lsh)
            for i, H in enumerate(lsh.keys[pickle.dumps("a")]):
                self.assertTrue(pickle.dumps("a") in lsh.hashtables[i][H])

            m3 = MinHash(18)
            self.assertRaises(ValueError, lsh.insert, "c", m3)

    def test_query_redis(self):
        with patch("redis.Redis", fake_redis):
            lsh = MinHashLSH(
                threshold=0.5,
                num_perm=16,
                prepickle=True,
                storage_config={"type": "redis", "redis": {"host": "localhost", "port": 6379}},
            )
            m1 = MinHash(16)
            m1.update(b"a")
            m2 = MinHash(16)
            m2.update(b"b")
            lsh.insert("a", m1)
            lsh.insert("b", m2)
            result = lsh.query(m1)
            self.assertTrue("a" in result)
            result = lsh.query(m2)
            self.assertTrue("b" in result)

            m3 = MinHash(18)
            self.assertRaises(ValueError, lsh.query, m3)

    def test_query_buffer_redis(self):
        with patch("redis.Redis", fake_redis):
            lsh = MinHashLSH(
                threshold=0.5,
                num_perm=16,
                prepickle=True,
                storage_config={"type": "redis", "redis": {"host": "localhost", "port": 6379}},
            )
            m1 = MinHash(16)
            m1.update(b"a")
            m2 = MinHash(16)
            m2.update(b"b")
            lsh.insert("a", m1)
            lsh.insert("b", m2)
            lsh.query(m1)
            lsh.add_to_query_buffer(m1)
            result = lsh.collect_query_buffer()
            self.assertTrue("a" in result)
            lsh.add_to_query_buffer(m2)
            result = lsh.collect_query_buffer()
            self.assertTrue("b" in result)

            m3 = MinHash(18)
            self.assertRaises(ValueError, lsh.add_to_query_buffer, m3)

    def test_insertion_session(self):
        lsh = MinHashLSH(threshold=0.5, num_perm=16)
        m1 = MinHash(16)
        m1.update(b"a")
        m2 = MinHash(16)
        m2.update(b"b")
        data = [("a", m1), ("b", m2)]
        with lsh.insertion_session() as session:
            for key, minhash in data:
                session.insert(key, minhash)
        for t in lsh.hashtables:
            self.assertTrue(len(t) >= 1)
            items = []
            for H in t:
                items.extend(t[H])
            self.assertTrue("a" in items)
            self.assertTrue("b" in items)
        self.assertTrue("a" in lsh)
        self.assertTrue("b" in lsh)
        for i, H in enumerate(lsh.keys["a"]):
            self.assertTrue("a" in lsh.hashtables[i][H])

    def test_clear(self):
        lsh = MinHashLSH(num_perm=16, params=(4, 4))
        signature = MinHash(16, scheme="legacy")
        lsh.insert("a", signature)
        lsh.insert("b", signature)

        lsh.clear()
        lsh.clear()
        self.assertEqual(lsh.query(signature), [])
        self.assertNotIn("a", lsh)
        self.assertNotIn("b", lsh)
        self.assertEqual(lsh.get_counts(), [{} for _ in range(lsh.b)])

        new_signature = MinHash(16, scheme="affine32")
        lsh.insert("a", new_signature)
        self.assertEqual(lsh.query(new_signature), ["a"])

    def test_deletion_session(self):
        lsh = MinHashLSH(threshold=0.5, num_perm=16)
        m1 = MinHash(16)
        m1.update(b"a")
        m2 = MinHash(16)
        m2.update(b"b")
        m3 = MinHash(16)
        m3.update(b"c")
        lsh.insert("a", m1)
        lsh.insert("b", m2)
        lsh.insert("c", m3)

        keys_to_delete = ["a", "b"]
        with lsh.deletion_session() as session:
            for key in keys_to_delete:
                session.remove(key)

        # Verify deletions
        self.assertTrue("a" not in lsh.keys)
        self.assertTrue("b" not in lsh.keys)
        self.assertTrue("c" in lsh.keys)

        for table in lsh.hashtables:
            for H in table:
                self.assertTrue("a" not in table[H])
                self.assertTrue("b" not in table[H])

    def test_count(self):
        lsh = MinHashLSH(num_perm=16, params=(2, 8))
        self.assertEqual(lsh.count(), 0)

        m = MinHash(16)
        m.update(b"apple")
        lsh.insert("a", m)
        lsh.insert("b", m)
        self.assertEqual(lsh.count(), 2)

        lsh.remove("a")
        self.assertEqual(lsh.count(), 1)

        lsh.clear()
        self.assertEqual(lsh.count(), 0)

        with lsh.insertion_session() as session:
            session.insert("c", m)
            session.insert("d", m)
        self.assertEqual(lsh.count(), 2)

        with lsh.deletion_session() as session:
            session.remove("c")
        self.assertEqual(lsh.count(), 1)

        other = MinHashLSH(num_perm=16, params=(2, 8))
        other.insert("e", m)
        lsh.merge(other)
        self.assertEqual(lsh.count(), 2)

    def test_count_uses_key_storage_only(self):
        lsh = MinHashLSH(num_perm=16, params=(2, 8))
        lsh.keys = Mock(size=Mock(return_value=9))
        bucket = Mock(
            size=Mock(side_effect=AssertionError("count() must not inspect buckets")),
            itemcounts=Mock(side_effect=AssertionError("count() must not inspect buckets")),
            keys=Mock(side_effect=AssertionError("count() must not inspect buckets")),
        )
        lsh.hashtables = [bucket, bucket]
        self.assertEqual(lsh.count(), 9)
        lsh.keys.size.assert_called_once_with()

    def test_count_redis(self):
        with patch("redis.Redis", fake_redis):
            lsh = MinHashLSH(
                num_perm=16,
                params=(2, 8),
                prepickle=False,
                storage_config={"type": "redis", "redis": {"host": "localhost", "port": 6379}},
            )
            self.assertEqual(lsh.count(), 0)

            m = MinHash(16)
            m.update(b"apple")
            lsh.insert(b"a", m)
            lsh.insert(b"b", m)
            self.assertEqual(lsh.count(), 2)

            lsh.remove(b"a")
            self.assertEqual(lsh.count(), 1)

            lsh.clear()
            self.assertEqual(lsh.count(), 0)

    def test_get_counts(self):
        lsh = MinHashLSH(threshold=0.5, num_perm=16)
        m1 = MinHash(16)
        m1.update(b"a")
        m2 = MinHash(16)
        m2.update(b"b")
        lsh.insert("a", m1)
        lsh.insert("b", m2)
        counts = lsh.get_counts()
        self.assertEqual(len(counts), lsh.b)
        for table in counts:
            self.assertEqual(sum(table.values()), 2)

    def test_merge(self):
        lsh1 = MinHashLSH(threshold=0.5, num_perm=16)
        m1 = MinHash(16)
        m1.update(b"a")
        m2 = MinHash(16)
        m2.update(b"b")
        lsh1.insert("a", m1)
        lsh1.insert("b", m2)

        lsh2 = MinHashLSH(threshold=0.5, num_perm=16)
        m3 = MinHash(16)
        m3.update(b"c")
        m4 = MinHash(16)
        m4.update(b"d")
        lsh2.insert("c", m1)
        lsh2.insert("d", m2)

        lsh1.merge(lsh2)
        for t in lsh1.hashtables:
            self.assertTrue(len(t) >= 1)
            items = []
            for H in t:
                items.extend(t[H])
            self.assertTrue("c" in items)
            self.assertTrue("d" in items)
        self.assertTrue("a" in lsh1)
        self.assertTrue("b" in lsh1)
        self.assertTrue("c" in lsh1)
        self.assertTrue("d" in lsh1)
        for i, H in enumerate(lsh1.keys["c"]):
            self.assertTrue("c" in lsh1.hashtables[i][H])

        self.assertTrue(lsh1.merge, lsh2)
        self.assertRaises(ValueError, lsh1.merge, lsh2, check_overlap=True)

        m5 = MinHash(16)
        m5.update(b"e")
        lsh3 = MinHashLSH(threshold=0.5, num_perm=16)
        lsh3.insert("a", m5)

        self.assertRaises(ValueError, lsh1.merge, lsh3, check_overlap=True)

        lsh1.merge(lsh3)

        m6 = MinHash(16)
        m6.update(b"e")
        lsh4 = MinHashLSH(threshold=0.5, num_perm=16)
        lsh4.insert("a", m6)

        lsh1.merge(lsh4, check_overlap=False)

    def test_merge_shared_key(self):
        a, b = MinHash(16), MinHash(16)
        a.update(b"a")
        b.update(b"b")

        def build(minhash):
            lsh = MinHashLSH(threshold=0.5, num_perm=16)
            lsh.insert("a", minhash)
            return lsh

        for second in (a, b):
            with self.subTest(equal_sketches=second is a):
                lsh, copy = build(a), build(a)
                lsh.merge(build(second))
                copy.clear()
                copy.merge(lsh)
                self.assertEqual(copy.query(a), ["a"])
                self.assertEqual(copy.query(second), ["a"])
                self.assertEqual(
                    [sorted(t.values()) for t in lsh.get_subset_counts("a")],
                    [sorted(t.values()) for t in lsh.get_counts()],
                )
                lsh.remove("a")
                self.assertEqual(lsh.query(a), [])
                self.assertEqual(lsh.query(second), [])
                self.assertTrue(lsh.is_empty())

    def test_remove_from_index_merged_with_2_1_0(self):
        a, b = MinHash(4), MinHash(4)
        a.update(b"a")
        b.update(b"b")
        for first, second, sketch in (("a", "b", b), ("b", "a", a)):
            with self.subTest(first=first):
                lsh = pickle.loads(base64.b64decode(MERGED_INDEX_2_1_0))
                lsh.remove(first)
                self.assertNotIn(first, lsh)
                self.assertEqual(lsh.query(sketch), [second])
                self.assertEqual([list(counts.values()) for counts in lsh.get_counts()], [[1], [1]])
                lsh.remove(second)
                self.assertEqual(lsh.get_counts(), [{}, {}])

    def test_merge_rejects_different_band_hash_functions(self):
        minhash = MinHash(16)
        minhash.update(b"value")
        destination = MinHashLSH(threshold=0.5, num_perm=16, hashfunc=first_band_hash)
        source = MinHashLSH(threshold=0.5, num_perm=16, hashfunc=second_band_hash)
        source.insert("source", minhash)

        with self.assertRaisesRegex(ValueError, "different initialization parameters"):
            destination.merge(source)
        self.assertNotIn("source", destination)

    def test_merge_rejects_different_key_serialization(self):
        minhash = MinHash(16)
        minhash.update(b"value")
        destination = MinHashLSH(threshold=0.5, num_perm=16, prepickle=False)
        source = MinHashLSH(threshold=0.5, num_perm=16, prepickle=True)
        source.insert("source", minhash)

        with self.assertRaisesRegex(ValueError, "different initialization parameters"):
            destination.merge(source)
        self.assertNotIn("source", destination)

    def test_merge_redis(self):
        with patch("redis.Redis", fake_redis):
            lsh1 = MinHashLSH(
                threshold=0.5,
                num_perm=16,
                prepickle=True,
                storage_config={"type": "redis", "redis": {"host": "localhost", "port": 6379}},
            )
            lsh2 = MinHashLSH(
                threshold=0.5,
                num_perm=16,
                prepickle=True,
                storage_config={"type": "redis", "redis": {"host": "localhost", "port": 6379}},
            )

            m1 = MinHash(16)
            m1.update(b"a")
            m2 = MinHash(16)
            m2.update(b"b")
            lsh1.insert("a", m1)
            lsh1.insert("b", m2)

            m3 = MinHash(16)
            m3.update(b"c")
            m4 = MinHash(16)
            m4.update(b"d")
            lsh2.insert("c", m3)
            lsh2.insert("d", m4)

            lsh1.merge(lsh2)
            for t in lsh1.hashtables:
                self.assertTrue(len(t) >= 1)
                items = []
                for H in t:
                    items.extend(t[H])
                self.assertTrue(pickle.dumps("c") in items)
                self.assertTrue(pickle.dumps("d") in items)
            self.assertTrue("a" in lsh1)
            self.assertTrue("b" in lsh1)
            self.assertTrue("c" in lsh1)
            self.assertTrue("d" in lsh1)
            for i, H in enumerate(lsh1.keys[pickle.dumps("c")]):
                self.assertTrue(pickle.dumps("c") in lsh1.hashtables[i][H])

            self.assertTrue(lsh1.merge, lsh2)
            self.assertRaises(ValueError, lsh1.merge, lsh2, check_overlap=True)

            m5 = MinHash(16)
            m5.update(b"e")
            lsh3 = MinHashLSH(
                threshold=0.5,
                num_perm=16,
                prepickle=True,
                storage_config={"type": "redis", "redis": {"host": "localhost", "port": 6379}},
            )
            lsh3.insert("a", m5)

            self.assertRaises(ValueError, lsh1.merge, lsh3, check_overlap=True)

            m6 = MinHash(16)
            m6.update(b"e")
            lsh4 = MinHashLSH(
                threshold=0.5,
                num_perm=16,
                prepickle=True,
                storage_config={"type": "redis", "redis": {"host": "localhost", "port": 6379}},
            )
            lsh4.insert("a", m6)

            lsh1.merge(lsh4, check_overlap=False)

    def test_merge_self_is_noop_and_respects_check_overlap(self):
        m = MinHash(16)
        m.update(b"a")
        lsh = MinHashLSH(num_perm=16, params=(4, 4))
        lsh.merge(lsh)
        lsh.merge(lsh, check_overlap=True)
        self.assertIsNone(lsh._minhash_scheme)

        lsh.insert("a", m)
        lsh.insert("b", m)
        lsh.merge(lsh)
        self.assertEqual(len(lsh.keys["a"]), lsh.b)
        self.assertEqual(len(lsh.keys["b"]), lsh.b)
        self.assertEqual(sorted(lsh.query(m)), ["a", "b"])
        self.assertEqual([sum(c.values()) for c in lsh.get_counts()], [2] * lsh.b)

        with self.assertRaisesRegex(ValueError, "overlapping"):
            lsh.merge(lsh, check_overlap=True)

        alias = MinHashLSH(num_perm=16, params=(4, 4))
        alias.keys = lsh.keys
        alias.hashtables = lsh.hashtables
        alias._minhash_scheme = lsh._minhash_scheme
        lsh.merge(alias)
        self.assertEqual(len(lsh.keys["a"]), lsh.b)

    def test_merge_does_not_poison_scheme_when_empty_or_failed(self):
        m_legacy = MinHash(16, scheme="legacy")
        m_legacy.update(b"a")
        m_affine = MinHash(16, scheme="affine32")
        m_affine.update(b"b")

        # Removing all keys leaves source empty; merging it must not lock dest to legacy.
        source = MinHashLSH(num_perm=16, params=(2, 4))
        source.insert("old", m_legacy)
        source.remove("old")
        self.assertTrue(source.is_empty())

        dest = MinHashLSH(num_perm=16, params=(2, 4))
        dest.merge(source)
        self.assertIsNone(dest._minhash_scheme)
        dest.insert("new", m_affine)
        self.assertEqual(dest.query(m_affine), ["new"])

        # A failure before writing any key must not lock dest to source's scheme.
        nonempty = MinHashLSH(num_perm=16, params=(2, 4))
        nonempty.insert("leg", m_legacy)
        failing = MinHashLSH(num_perm=16, params=(2, 4))
        with (
            patch.object(failing.keys, "insert", side_effect=RuntimeError("write failed")),
            self.assertRaisesRegex(RuntimeError, "write failed"),
        ):
            failing.merge(nonempty)
        self.assertIsNone(failing._minhash_scheme)
        failing.insert("aff", m_affine)
        self.assertEqual(failing.query(m_affine), ["aff"])

    def test_failed_insert_does_not_poison_scheme(self):
        m_affine = MinHash(16, scheme="affine32")
        m_affine.update(b"a")
        m_legacy = MinHash(16, scheme="legacy")
        m_legacy.update(b"b")

        # Rejected prepickle key type must not lock an empty index to affine32.
        lsh = MinHashLSH(num_perm=16, params=(2, 4), prepickle=True)
        with self.assertRaises(TypeError):
            lsh.insert(UnsafeKey(), m_affine)
        self.assertIsNone(lsh._minhash_scheme)
        lsh.insert("ok", m_legacy)
        self.assertEqual(lsh.query(m_legacy), ["ok"])

        # Rejected non-bytes key on Redis must not lock an empty index to affine32.
        config = {"type": "redis", "basename": b"shared_scheme", "redis": {"host": "localhost", "port": 6379}}
        with patch("redis.Redis", fake_redis):
            redis_lsh = MinHashLSH(num_perm=16, params=(2, 4), storage_config=config, prepickle=False)
            with self.assertRaises(TypeError):
                redis_lsh.insert("str-key", m_affine)
            self.assertIsNone(redis_lsh._minhash_scheme)
            redis_lsh.insert(b"leg", m_legacy)
            self.assertEqual(redis_lsh.query(m_legacy), [b"leg"])

            # Duplicate key on an index whose scheme is not yet known must not lock scheme.
            redis_lsh._minhash_scheme = None
            with self.assertRaisesRegex(ValueError, "already exists"):
                redis_lsh.insert(b"leg", m_affine)
            self.assertIsNone(redis_lsh._minhash_scheme)
            redis_lsh.insert(b"leg2", m_legacy)

        # Storage write failure must not lock an empty index.
        broken = MinHashLSH(num_perm=16, params=(2, 4))
        with (
            patch.object(broken.keys, "insert", side_effect=RuntimeError("storage down")),
            self.assertRaisesRegex(RuntimeError, "storage down"),
        ):
            broken.insert("k", m_affine)
        self.assertIsNone(broken._minhash_scheme)
        broken.insert("k", m_legacy)
        self.assertEqual(broken.query(m_legacy), ["k"])

    def test_redis_deletion_session(self):
        with patch("redis.Redis", fake_redis):
            lsh = MinHashLSH(
                threshold=0.5,
                num_perm=16,
                prepickle=True,
                storage_config={"type": "redis", "redis": {"host": "localhost", "port": 6379}},
            )

            # The library's RedisBuffer is not completely compatible with mockredis.
            # In order to account for this, we:
            # 1. Replace the buffer with mockredis's own simple pipeline, which can execute.
            # 2. Patch __init__ to prevent the buffer flush from resetting the storage object
            #    and wiping mock data.
            storage_objects = [lsh.keys, *lsh.hashtables]
            for storage in storage_objects:
                storage._buffer = storage._redis.pipeline()
            # 3. Replace EVAL on the hash tables, because mockredis needs a Lua interpreter for it.
            for table in lsh.hashtables:
                table._buffer.eval = lambda script, numkeys, redis_key, name, val, key, r=table._redis: r.srem(
                    redis_key, val
                )

            m1 = MinHash(16)
            m1.update(b"a")
            m2 = MinHash(16)
            m2.update(b"b")
            m3 = MinHash(16)
            m3.update(b"c")
            lsh.insert("a", m1)
            lsh.insert("b", m2)
            lsh.insert("c", m3)

            keys_to_delete = ["a", "b"]

            with (
                patch.object(type(lsh.keys), "__init__", lambda self, config, name: None),
                lsh.deletion_session() as session,
            ):
                for key in keys_to_delete:
                    session.remove(key)

            # Verify deletions
            self.assertTrue("a" not in lsh)
            self.assertTrue("b" not in lsh)
            self.assertTrue("c" in lsh)

            # Verify underlying storage
            for table in lsh.hashtables:
                for H in table:
                    items = table[H]
                    self.assertTrue("a".encode("utf8") not in items)
                    self.assertTrue("b".encode("utf8") not in items)


@unittest.skipUnless(DO_TEST_REDIS, "DO_TEST_REDIS not set")
class TestRedisListStorageRemoveVal(unittest.TestCase):
    def _check_remove_val(self, buffer):
        storage = ordered_storage({"type": "redis", "redis": {"host": "localhost", "port": 6379}})
        self.addCleanup(lambda: storage.keys() and storage.remove(*storage.keys()))
        storage.insert(b"k", b"a", b"v", b"v", b"b")

        def remove_val(val):
            storage.remove_val(b"k", val, buffer=buffer)
            if buffer:
                storage.empty_buffer()

        # Only one occurrence of a repeated value is removed per call.
        remove_val(b"v")
        self.assertEqual(storage.get(b"k"), [b"a", b"v", b"b"])
        remove_val(b"v")
        self.assertEqual(storage.get(b"k"), [b"a", b"b"])

        remove_val(b"a")
        remove_val(b"b")
        self.assertEqual(storage.get(b"k"), [])
        self.assertNotIn(b"k", storage.keys())
        self.assertFalse(storage.has_key(b"k"))

    def test_remove_val(self):
        self._check_remove_val(buffer=False)

    def test_remove_val_buffered(self):
        self._check_remove_val(buffer=True)


@unittest.skipUnless(DO_TEST_REDIS, "DO_TEST_REDIS not set")
class TestRedisSetStorageRemoveVal(unittest.TestCase):
    def test_remove_val(self):
        for buffer in (False, True):
            with self.subTest(buffer=buffer):
                storage = unordered_storage({"type": "redis", "redis": {"host": "localhost", "port": 6379}})
                self.addCleanup(lambda storage=storage: storage.keys() and storage.remove(*storage.keys()))
                storage.insert(b"k", b"a", b"b")
                for val, has_key in ((b"a", True), (b"b", False)):
                    storage.remove_val(b"k", val, buffer=buffer)
                    if buffer:
                        storage.empty_buffer()
                    self.assertEqual(storage.has_key(b"k"), has_key)


class TestMissingStorageDriver(unittest.TestCase):
    def test_error_names_the_extra(self):
        for storage_type in ("redis", "cassandra"):
            for storage in (ordered_storage, unordered_storage):
                with (
                    self.subTest(storage_type=storage_type, storage=storage.__name__),
                    patch(f"datasketch.storage.{storage_type}", None),
                    self.assertRaisesRegex(ImportError, rf"datasketch\[{storage_type}\]"),
                ):
                    storage({"type": storage_type, storage_type: {}})

    def test_missing_pymongo_raises_import_error(self):
        for storage in (ordered_storage, unordered_storage):
            with (
                self.subTest(storage=storage.__name__),
                patch("datasketch.storage.pymongo", None),
                self.assertRaisesRegex(ImportError, "pymongo"),
            ):
                storage({"type": "mongo", "mongo": {}})


class TestWeightedMinHashLSH(unittest.TestCase):
    def test_init(self):
        lsh = MinHashLSH(threshold=0.8)
        self.assertTrue(lsh.is_empty())
        b1, r1 = lsh.b, lsh.r
        lsh = MinHashLSH(threshold=0.8, weights=(0.2, 0.8))
        b2, r2 = lsh.b, lsh.r
        self.assertTrue(b1 < b2)
        self.assertTrue(r1 > r2)

    def test__H(self):
        """Check _H output consistent bytes length given
        the same concatenated hash value size.
        """
        mg = WeightedMinHashGenerator(100, sample_size=128)
        for _l in range(2, mg.sample_size + 1, 16):
            m = mg.minhash(np.random.randint(1, 99999999, 100))
            lsh = MinHashLSH(num_perm=128)
            lsh.insert("m", m)
            sizes = [len(H) for ht in lsh.hashtables for H in ht]
            self.assertTrue(all(sizes[0] == s for s in sizes))

    def test_insert(self):
        lsh = MinHashLSH(threshold=0.5, num_perm=4)
        mg = WeightedMinHashGenerator(10, 4)
        m1 = mg.minhash(np.random.uniform(1, 10, 10))
        m2 = mg.minhash(np.random.uniform(1, 10, 10))
        lsh.insert("a", m1)
        lsh.insert("b", m2)
        for t in lsh.hashtables:
            self.assertTrue(len(t) >= 1)
            items = []
            for H in t:
                items.extend(t[H])
            self.assertTrue("a" in items)
            self.assertTrue("b" in items)
        self.assertTrue("a" in lsh)
        self.assertTrue("b" in lsh)
        for i, H in enumerate(lsh.keys["a"]):
            self.assertTrue("a" in lsh.hashtables[i][H])

        mg = WeightedMinHashGenerator(10, 5)
        m3 = mg.minhash(np.random.uniform(1, 10, 10))
        self.assertRaises(ValueError, lsh.insert, "c", m3)

    def test_query(self):
        lsh = MinHashLSH(threshold=0.5, num_perm=4)
        mg = WeightedMinHashGenerator(10, 4)
        m1 = mg.minhash(np.random.uniform(1, 10, 10))
        m2 = mg.minhash(np.random.uniform(1, 10, 10))
        lsh.insert("a", m1)
        lsh.insert("b", m2)
        result = lsh.query(m1)
        self.assertTrue("a" in result)
        result = lsh.query(m2)
        self.assertTrue("b" in result)

        mg = WeightedMinHashGenerator(10, 5)
        m3 = mg.minhash(np.random.uniform(1, 10, 10))
        self.assertRaises(ValueError, lsh.query, m3)

    def test_remove(self):
        lsh = MinHashLSH(threshold=0.5, num_perm=4)
        mg = WeightedMinHashGenerator(10, 4)
        m1 = mg.minhash(np.random.uniform(1, 10, 10))
        m2 = mg.minhash(np.random.uniform(1, 10, 10))
        lsh.insert("a", m1)
        lsh.insert("b", m2)

        lsh.remove("a")
        self.assertTrue("a" not in lsh.keys)
        for table in lsh.hashtables:
            for H in table:
                self.assertGreater(len(table[H]), 0)
                self.assertTrue("a" not in table[H])

        self.assertRaises(ValueError, lsh.remove, "c")

    def test_pickle(self):
        lsh = MinHashLSH(threshold=0.5, num_perm=4)
        mg = WeightedMinHashGenerator(10, 4)
        m1 = mg.minhash(np.random.uniform(1, 10, 10))
        m2 = mg.minhash(np.random.uniform(1, 10, 10))
        lsh.insert("a", m1)
        lsh.insert("b", m2)
        lsh2 = pickle.loads(pickle.dumps(lsh))

        result = lsh2.query(m1)
        self.assertTrue("a" in result)
        result = lsh2.query(m2)
        self.assertTrue("b" in result)


class TestAsyncMinHashLSHKeySerialization(unittest.IsolatedAsyncioTestCase):
    async def test_query_rejects_executable_pickle_from_backend(self):
        global backend_payload_executed
        backend_payload_executed = False
        minhash = MinHash(16)
        minhash.update(b"value")
        lsh = AsyncMinHashLSH(
            num_perm=16,
            params=(4, 4),
            storage_config={"type": "aiomongo"},
            prepickle=True,
        )
        payload = pickle.dumps(UnsafeKey())
        lsh.hashtables = [
            Mock(get=AsyncMock(return_value=[payload]), has_key=AsyncMock(return_value=True)) for _ in range(lsh.b)
        ]

        with self.assertRaisesRegex(pickle.UnpicklingError, "forbidden"):
            await lsh.query(minhash)
        self.assertFalse(backend_payload_executed)
        for hashtable in lsh.hashtables:
            hashtable.get.assert_awaited_once()
        with self.assertRaisesRegex(pickle.UnpicklingError, "forbidden"):
            await lsh._query_b(minhash, lsh.b)
        self.assertFalse(backend_payload_executed)

    async def test_prepickle_paths_use_restricted_serialization(self):
        minhash = MinHash(16)
        minhash.update(b"value")
        lsh = AsyncMinHashLSH(
            num_perm=16,
            params=(4, 4),
            storage_config={"type": "aiomongo"},
            prepickle=True,
        )
        serialized_key = dumps_key("safe")
        band_hashes = [lsh._H(minhash.hashvalues[start:end]) for start, end in lsh.hashranges]
        lsh.keys = Mock(
            has_key=AsyncMock(return_value=True),
            insert=AsyncMock(),
            get=AsyncMock(return_value=band_hashes),
            getmany=AsyncMock(return_value=[band_hashes]),
            remove=AsyncMock(),
        )
        lsh.hashtables = [
            Mock(
                insert=AsyncMock(),
                get=AsyncMock(return_value=[serialized_key]),
                has_key=AsyncMock(return_value=True),
                remove_val=AsyncMock(),
                remove=AsyncMock(),
            )
            for _ in range(lsh.b)
        ]

        await lsh._insert("safe", minhash, check_duplication=False)
        self.assertEqual(await lsh.query(minhash), ["safe"])
        self.assertTrue(await lsh.has_key("safe"))
        self.assertEqual(await lsh._query_b(minhash, lsh.b), {"safe"})
        self.assertEqual(len(await lsh.get_subset_counts("safe")), lsh.b)

        for hashtable in lsh.hashtables:
            hashtable.get.return_value = []
        await lsh.remove("safe")
        lsh.keys.remove.assert_awaited_once_with(serialized_key, buffer=False)


if __name__ == "__main__":
    unittest.main()

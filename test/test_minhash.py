import pickle
import unittest

import numpy as np
import pytest

from datasketch import minhash
from datasketch.b_bit_minhash import bBitMinHash
from test.utils import fake_hash_func


class TestMinHash(unittest.TestCase):
    def test_init(self):
        m1 = minhash.MinHash(4, 1, hashfunc=fake_hash_func)
        m2 = minhash.MinHash(4, 1, hashfunc=fake_hash_func)
        self.assertTrue(np.array_equal(m1.hashvalues, m2.hashvalues))
        self.assertTrue(np.array_equal(m1.permutations, m2.permutations))

    def test_is_empty(self):
        m = minhash.MinHash()
        self.assertTrue(m.is_empty())

    def test_update(self):
        m1 = minhash.MinHash(4, 1, hashfunc=fake_hash_func)
        m2 = minhash.MinHash(4, 1, hashfunc=fake_hash_func)
        m1.update(12)
        for i in range(4):
            self.assertTrue(m1.hashvalues[i] < m2.hashvalues[i])

    def test_update_batch(self):
        m1 = minhash.MinHash(4, 1, hashfunc=fake_hash_func)
        m2 = minhash.MinHash(4, 1, hashfunc=fake_hash_func)
        m1.update_batch([12, 24])
        for i in range(4):
            self.assertTrue(m1.hashvalues[i] < m2.hashvalues[i])

        m1 = minhash.MinHash(4, 1, hashfunc=fake_hash_func)
        m1.update(12)
        m1.update(24)
        m2 = minhash.MinHash(4, 1, hashfunc=fake_hash_func)
        m2.update_batch([12, 24])
        self.assertTrue(all(m1.hashvalues == m2.hashvalues))

    def test_jaccard(self):
        m1 = minhash.MinHash(4, 1, hashfunc=fake_hash_func)
        m2 = minhash.MinHash(4, 1, hashfunc=fake_hash_func)
        self.assertTrue(m1.jaccard(m2) == 1.0)
        m2.update(12)
        self.assertTrue(m1.jaccard(m2) == 0.0)
        m1.update(13)
        self.assertTrue(m1.jaccard(m2) < 1.0)

    def test_merge(self):
        m1 = minhash.MinHash(4, 1, hashfunc=fake_hash_func)
        m2 = minhash.MinHash(4, 1, hashfunc=fake_hash_func)
        m2.update(12)
        m1.merge(m2)
        self.assertTrue(m1.jaccard(m2) == 1.0)

    def test_union(self):
        m1 = minhash.MinHash(4, 1, gpu_mode="detect", hashfunc=fake_hash_func)
        m2 = minhash.MinHash(4, 1, gpu_mode="detect", hashfunc=fake_hash_func)
        m2.update(12)
        u = minhash.MinHash.union(m1, m2)
        self.assertTrue(u.jaccard(m2) == 1.0)
        self.assertIs(u.hashfunc, fake_hash_func)
        self.assertEqual(u._gpu_mode, "detect")
        u.update(13)

    def test_operations_reject_known_hash_mismatches(self):
        builtin = minhash.MinHash(4)
        custom = minhash.MinHash(4, hashfunc=fake_hash_func)
        first = minhash.MinHash(4, hashfunc=fake_hash_func, hashfunc_id="v1")
        second = minhash.MinHash(4, hashfunc=fake_hash_func, hashfunc_id="v2")
        wide = minhash.MinHash(4, hashfunc=minhash.sha1_hash64)
        for left, right in [(builtin, custom), (builtin, wide), (first, second)]:
            with self.assertRaisesRegex(ValueError, "hash function"):
                left.jaccard(right)
            with self.assertRaisesRegex(ValueError, "hash function"):
                right.merge(left)
            with self.assertRaisesRegex(ValueError, "hash function"):
                minhash.MinHash.union(left, right)
        # An unidentified first argument must not hide a later conflict.
        with self.assertRaisesRegex(ValueError, "hash function"):
            minhash.MinHash.union(custom, first, second)

    def test_custom_hash_identifier(self):
        with self.assertRaisesRegex(ValueError, "hashfunc_id"):
            minhash.MinHash(4, hashfunc=fake_hash_func, hashfunc_id=1)
        first = minhash.MinHash(4, hashfunc=fake_hash_func, hashfunc_id="v1")
        second = minhash.MinHash(4, hashfunc=lambda value: value, hashfunc_id="v1")
        first.update(2)
        second.update(2)
        self.assertEqual(first.jaccard(second), 1.0)
        self.assertEqual(first.copy().hashfunc_id, "v1")
        self.assertEqual(minhash.MinHash.union(first, second).hashfunc_id, "v1")
        self.assertEqual(pickle.loads(pickle.dumps(first)).hashfunc_id, "v1")

    def test_custom_id_cannot_mask_builtin_mismatch(self):
        first = minhash.MinHash(4, hashfunc_id="same")
        for other in (minhash.sha1_hash64, fake_hash_func):
            with self.assertRaisesRegex(ValueError, "hash function"):
                first.jaccard(minhash.MinHash(4, hashfunc=other, hashfunc_id="same"))

    def test_pickle(self):
        m = minhash.MinHash(4, 1, hashfunc=fake_hash_func)
        m.update(123)
        m.update(45)
        p = pickle.loads(pickle.dumps(m))
        self.assertEqual(p.seed, m.seed)
        self.assertTrue(np.array_equal(p.hashvalues, m.hashvalues))
        self.assertTrue(np.array_equal(p.permutations, m.permutations))

    def test_eq(self):
        m1 = minhash.MinHash(4, 1, hashfunc=fake_hash_func)
        m2 = minhash.MinHash(4, 1, hashfunc=fake_hash_func)
        m3 = minhash.MinHash(4, 2, hashfunc=fake_hash_func)
        m4 = minhash.MinHash(8, 1, hashfunc=fake_hash_func)
        m5 = minhash.MinHash(4, 1, hashfunc=fake_hash_func)
        m1.update(11)
        m2.update(12)
        m3.update(11)
        m4.update(11)
        m5.update(11)
        self.assertNotEqual(m1, m2)
        self.assertNotEqual(m1, m3)
        self.assertNotEqual(m1, m4)
        self.assertEqual(m1, m5)

        m1.update(12)
        m2.update(11)
        self.assertEqual(m1, m2)

    def test_count(self):
        m = minhash.MinHash(hashfunc=fake_hash_func)
        m.update(11)
        m.update(123)
        m.update(92)
        m.update(98)
        m.update(123218)
        m.update(32)
        c = m.count()
        self.assertGreaterEqual(c, 0)

    def test_byte_tokens(self):
        m = minhash.MinHash(4, 1)  # default scheme "affine32"
        m.update(b"Hello")
        self.assertListEqual(
            m.hashvalues.tolist(),
            [3231258861, 1388533999, 831950533, 1845606703],
        )
        m = minhash.MinHash(4, 1, scheme="affine64")
        m.update(b"Hello")
        self.assertListEqual(
            m.hashvalues.tolist(),
            [17263807126536662982, 6203611050164820875, 4141308390362884389, 4915270424612038026],
        )
        m = minhash.MinHash(4, 1, scheme="legacy")
        m.update(b"Hello")
        self.assertListEqual(
            m.hashvalues.tolist(),
            [734825475, 960773806, 359816889, 342714745],
        )

    def test_bulk(self):
        kwargs = dict(num_perm=4, seed=1, hashfunc=fake_hash_func)
        b = [[n * 4 for n in range(4)]] * 2
        m1 = minhash.MinHash(**kwargs)
        m1.update_batch(b[0])
        m2, m3 = minhash.MinHash.bulk(b, **kwargs)
        self.assertTrue(np.array_equal(m1.hashvalues, m2.hashvalues))
        self.assertTrue(np.array_equal(m1.hashvalues, m3.hashvalues))


@pytest.mark.parametrize("scheme", ["affine32", "affine64", "legacy"])
def test_changing_permutations_does_not_affect_other_minhashes(scheme):
    first = minhash.MinHash(num_perm=16, seed=7, scheme=scheme)
    expected = first.permutations.copy()
    first.permutations[:] = 1

    second = minhash.MinHash(num_perm=16, seed=7, scheme=scheme)
    np.testing.assert_array_equal(second.permutations, expected)
    # Not taken from an entry for another seed, size or scheme
    assert not np.array_equal(minhash.MinHash(num_perm=16, seed=8, scheme=scheme).permutations, expected)
    assert minhash.MinHash(num_perm=8, seed=7, scheme=scheme).permutations.shape == (2, 8)


def test_seed_none_gives_different_permutations():
    first = minhash.MinHash(num_perm=16, seed=None)
    second = minhash.MinHash(num_perm=16, seed=None)
    assert not np.array_equal(first.permutations, second.permutations)


def test_update_batch_limits_cpu_blocks(monkeypatch):
    m = minhash.MinHash(num_perm=16)
    block_bytes = 2 * m.hashvalues.nbytes
    monkeypatch.setattr(minhash, "_CPU_BLOCK_BYTES", block_bytes)
    convert = m._hash_input_array
    sizes = []

    def record_block(values):
        sizes.append(len(values))
        return convert(values)

    monkeypatch.setattr(m, "_hash_input_array", record_block)
    m.update_batch(str(i).encode() for i in range(5))
    assert sizes == [2, 2, 1]


@pytest.mark.parametrize("scheme", ["legacy", "affine32", "affine64"])
@pytest.mark.parametrize("count", [0, 1, 3, 4, 5, 9])
def test_update_batch_block_boundaries(monkeypatch, scheme, count):
    m = minhash.MinHash(num_perm=16, scheme=scheme)
    m.update(b"prior")
    expected = m.copy()
    monkeypatch.setattr(minhash, "_CPU_BLOCK_BYTES", 4 * m.hashvalues.nbytes)
    tokens = [str(i).encode() for i in range(count)]
    for token in tokens:
        expected.update(token)
    m.update_batch(iter(tokens))
    np.testing.assert_array_equal(m.hashvalues, expected.hashvalues)


def test_update_batch_late_failure(monkeypatch):
    m = minhash.MinHash(num_perm=16, hashfunc=int)
    m.update(42)
    before = m.hashvalues.copy()
    monkeypatch.setattr(minhash, "_CPU_BLOCK_BYTES", 1)

    def broken_input():
        yield 1
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        m.update_batch(broken_input())
    np.testing.assert_array_equal(m.hashvalues, before)
    with pytest.raises(ValueError, match="out of range"):
        m.update_batch([1, 2**32])
    np.testing.assert_array_equal(m.hashvalues, before)
    with pytest.raises(ValueError, match="invalid literal"):
        m.update_batch([1, "bad"])
    np.testing.assert_array_equal(m.hashvalues, before)


@pytest.mark.parametrize("scheme", ["legacy", "affine32", "affine64"])
@pytest.mark.parametrize("lengths", [(1, 128), (4, 8)])
def test_bbit_jaccard_requires_equal_lengths(scheme, lengths):
    first, second = [bBitMinHash(minhash.MinHash(num_perm=n, scheme=scheme)) for n in lengths]
    for left, right in [(first, second), (second, first)]:
        with pytest.raises(ValueError, match="different numbers of permutations"):
            left.jaccard(right)


@pytest.mark.parametrize("scheme", ["legacy", "affine32", "affine64"])
@pytest.mark.parametrize("num_perm", [1, 128])
def test_bbit_jaccard_equal_length_controls(scheme, num_perm):
    sketch = minhash.MinHash(num_perm=num_perm, scheme=scheme)
    sketch.update_batch([b"first", b"second"])
    first, second = bBitMinHash(sketch), bBitMinHash(sketch.copy())
    assert first.jaccard(second) == 1.0
    assert second.jaccard(first) == 1.0


@pytest.mark.parametrize("b", [1, 4, 32])
@pytest.mark.parametrize("r", [5e-324, 1e-310, 1000 / 2**64, 2e-16, 1e-12])
def test_bbit_jaccard_with_small_r_matches_limit(b, r):
    first, second = minhash.MinHash(), minhash.MinHash()
    first.update_batch([b"%d" % i for i in range(1000)])
    second.update_batch([b"%d" % i for i in range(500, 1500)])
    # r = 0 is defined as the limit for r -> 0.
    expected = bBitMinHash(first, b).jaccard(bBitMinHash(second, b))
    estimate = bBitMinHash(first, b, r).jaccard(bBitMinHash(second, b, r))
    assert estimate == pytest.approx(expected, abs=1e-2 if b == 32 else 1e-9)


@pytest.mark.parametrize("r1, r2", [(1e-310, 1e-310), (1e-310, 3e-310), (5e-324, 0.0), (1e-310, 0.5)])
def test_bbit_self_jaccard_with_subnormal_r(r1, r2):
    sketch = minhash.MinHash()
    sketch.update_batch([b"%d" % i for i in range(100)])
    first, second = bBitMinHash(sketch, r=r1), bBitMinHash(sketch, r=r2)
    assert first.jaccard(first) == 1.0
    assert np.isfinite(first.jaccard(second))
    assert first.jaccard(second) == second.jaccard(first)


@pytest.mark.parametrize("r", [-0.5, 1.5, float("nan")])
def test_bbit_rejects_r_outside_unit_interval(r):
    with pytest.raises(ValueError, match="r must be a float"):
        bBitMinHash(minhash.MinHash(), r=r)


class TestbBitMinHash(unittest.TestCase):
    def setUp(self):
        self.m = minhash.MinHash(hashfunc=fake_hash_func)
        self.m.update(11)
        self.m.update(123)
        self.m.update(92)
        self.m.update(98)
        self.m.update(123218)
        self.m.update(32)

    def test_init(self):
        bBitMinHash(self.m, 1)
        bBitMinHash(self.m, 2)
        bBitMinHash(self.m, 3)
        bBitMinHash(self.m, 4)
        bBitMinHash(self.m, 5)
        bBitMinHash(self.m, 8)
        bBitMinHash(self.m, 12)
        bBitMinHash(self.m, 16)
        bBitMinHash(self.m, 27)
        bBitMinHash(self.m, 32)

    def test_eq(self):
        m1 = minhash.MinHash(4, 1, hashfunc=fake_hash_func)
        m2 = minhash.MinHash(4, 1, hashfunc=fake_hash_func)
        m3 = minhash.MinHash(4, 2, hashfunc=fake_hash_func)
        m4 = minhash.MinHash(8, 1, hashfunc=fake_hash_func)
        m5 = minhash.MinHash(4, 1, hashfunc=fake_hash_func)
        m1.update(11)
        m2.update(12)
        m3.update(11)
        m4.update(11)
        m5.update(11)
        m1 = bBitMinHash(m1)
        m2 = bBitMinHash(m2)
        m3 = bBitMinHash(m3)
        m4 = bBitMinHash(m4)
        m5 = bBitMinHash(m5)
        self.assertNotEqual(m1, m2)
        self.assertNotEqual(m1, m3)
        self.assertNotEqual(m1, m4)
        self.assertEqual(m1, m5)

    def test_jaccard(self):
        m1 = minhash.MinHash(4, 1, hashfunc=fake_hash_func)
        m2 = minhash.MinHash(4, 1, hashfunc=fake_hash_func)
        bm1 = bBitMinHash(m1)
        bm2 = bBitMinHash(m2)
        self.assertTrue(bm1.jaccard(bm2) == 1.0)

        m2.update(12)
        bm2 = bBitMinHash(m2)
        self.assertTrue(bm1.jaccard(bm2) < 1.0)

        m1.update(13)
        bm1 = bBitMinHash(m1)
        self.assertTrue(bm1.jaccard(bm2) < 1.0)

    def test_calc_a_uses_exponential_bucket_count(self):
        r = 0.2
        b = 3
        expected = r * (1 - r) ** (2**b - 1) / (1 - (1 - r) ** (2**b))
        self.assertAlmostEqual(bBitMinHash(self.m, b, r)._calc_a(r, b), expected)

    def test_bytesize(self):
        s = bBitMinHash(self.m).bytesize()
        self.assertGreaterEqual(s, 8 * 2 + 4 + 1 + self.m.hashvalues.size / 64)

    def test_pickle(self):
        for num_perm in [1 << i for i in range(4, 10)]:
            m = minhash.MinHash(num_perm=num_perm, hashfunc=fake_hash_func)
            m.update(11)
            m.update(123)
            m.update(92)
            m.update(98)
            m.update(123218)
            m.update(32)
            for b in [1, 2, 3, 9, 27, 32]:
                bm = bBitMinHash(m, b)
                bm2 = pickle.loads(pickle.dumps(bm))
                self.assertEqual(bm, bm2)


if __name__ == "__main__":
    unittest.main()

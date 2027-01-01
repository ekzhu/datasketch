import pickle
import struct
import unittest
from array import array

import numpy as np

from datasketch import LeanMinHash, MinHash
from test.utils import fake_hash_func


class TestLeanMinHash(unittest.TestCase):
    def test_init(self):
        m1 = MinHash(4, 1, hashfunc=fake_hash_func)
        m2 = MinHash(4, 1, hashfunc=fake_hash_func)
        lm1 = LeanMinHash(m1)
        lm2 = LeanMinHash(m2)
        self.assertTrue(np.array_equal(lm1.hashvalues, lm2.hashvalues))
        self.assertTrue(np.array_equal(lm1.seed, lm2.seed))

        lm1 = LeanMinHash(seed=m1.seed, hashvalues=m1.hashvalues, scheme=m1.scheme)
        lm2 = LeanMinHash(seed=m2.seed, hashvalues=m2.hashvalues, scheme=m2.scheme)
        self.assertTrue(np.array_equal(lm1.hashvalues, lm2.hashvalues))
        self.assertTrue(np.array_equal(lm1.seed, lm2.seed))

    def test_is_empty(self):
        m = MinHash()
        lm = LeanMinHash(m)
        self.assertTrue(lm.is_empty())

    def test_update(self):
        m1 = MinHash(4, 1, hashfunc=fake_hash_func)
        try:
            lm1 = LeanMinHash(m1)
            lm1.update(12)
        except TypeError:
            pass
        else:
            raise Exception

    def test_update_batch(self):
        for scheme in ("affine32", "affine64", "legacy"):
            with self.subTest(scheme=scheme):
                m1 = MinHash(4, 1, hashfunc=fake_hash_func, scheme=scheme)
                lm1 = LeanMinHash(m1)
                before = lm1.hashvalues.copy()

                with self.assertRaisesRegex(TypeError, "Cannot update a LeanMinHash"):
                    lm1.update_batch([12, 24])

                with self.assertRaisesRegex(TypeError, "Cannot update a LeanMinHash"):
                    lm1.update_batch([])

                tokens = iter([12, 24])
                with self.assertRaisesRegex(TypeError, "Cannot update a LeanMinHash"):
                    lm1.update_batch(tokens)
                self.assertEqual(next(tokens), 12)
                np.testing.assert_array_equal(lm1.hashvalues, before)

    def test_jaccard(self):
        m1 = MinHash(4, 1, hashfunc=fake_hash_func)
        m2 = MinHash(4, 1, hashfunc=fake_hash_func)
        lm1 = LeanMinHash(m1)
        lm2 = LeanMinHash(m2)
        self.assertTrue(lm1.jaccard(lm2) == 1.0)
        m2.update(12)
        lm2 = LeanMinHash(m2)
        self.assertTrue(lm1.jaccard(lm2) == 0.0)
        m1.update(13)
        lm1 = LeanMinHash(m1)
        self.assertTrue(lm1.jaccard(lm2) < 1.0)

    def test_merge(self):
        m1 = MinHash(4, 1, hashfunc=fake_hash_func)
        m2 = MinHash(4, 1, hashfunc=fake_hash_func)
        m2.update(12)
        lm1 = LeanMinHash(m1)
        lm2 = LeanMinHash(m2)
        lm1.merge(lm2)
        self.assertTrue(lm1.jaccard(lm2) == 1.0)

    def test_union(self):
        m1 = MinHash(4, 1, hashfunc=fake_hash_func)
        m2 = MinHash(4, 1, hashfunc=fake_hash_func)
        m2.update(12)
        lm1 = LeanMinHash(m1)
        lm2 = LeanMinHash(m2)
        u = LeanMinHash.union(lm1, lm2)
        self.assertTrue(u.jaccard(lm2) == 1.0)

    def test_union_many_preserves_inputs(self):
        for scheme in ("legacy", "affine32", "affine64"):
            full = [MinHash(hashvalues=np.roll([1, 2, 3, 4], i), scheme=scheme) for i in range(4)]
            for cls, inputs in ((MinHash, full), (LeanMinHash, list(map(LeanMinHash, full)))):
                with self.subTest(scheme=scheme, cls=cls):
                    expected = [m.hashvalues.copy() for m in inputs]
                    result = cls.union(*inputs)
                    np.testing.assert_array_equal(result.hashvalues, [1, 1, 1, 1])
                    self.assertEqual(result.hashvalues.dtype, expected[0].dtype)
                    for sketch, values in zip(inputs, expected):
                        np.testing.assert_array_equal(sketch.hashvalues, values)
                        self.assertFalse(np.shares_memory(result.hashvalues, sketch.hashvalues))

    def test_bytesize(self):
        m1 = MinHash(4, 1, hashfunc=fake_hash_func, scheme="legacy")
        lm1 = LeanMinHash(m1)
        self.assertTrue(lm1.bytesize() == (4 * 4) + 4 + 8)
        # The affine formats add one scheme code byte (shown here with "<",
        # which has no alignment padding).
        m2 = MinHash(4, 1, hashfunc=fake_hash_func, scheme="affine32")
        self.assertEqual(LeanMinHash(m2).bytesize("<"), (4 * 4) + 4 + 8 + 1)
        m3 = MinHash(4, 1, hashfunc=fake_hash_func, scheme="affine64")
        self.assertEqual(LeanMinHash(m3).bytesize("<"), (8 * 4) + 4 + 8 + 1)

    def test_serialize(self):
        m1 = MinHash(2, 1, hashfunc=fake_hash_func)
        lm1 = LeanMinHash(m1)
        buf = bytearray(lm1.bytesize())
        # Only test for syntax
        lm1.serialize(buf)

        m2 = MinHash(2, 1, hashfunc=fake_hash_func)
        m2.update(123)
        lm2 = LeanMinHash(m2)
        size = lm1.bytesize()
        buf = bytearray(size * 2)
        # Slicing the bytearray itself would serialize into a copy.
        view = memoryview(buf)
        lm1.serialize(view)
        lm2.serialize(view[size:])
        self.assertEqual(LeanMinHash.deserialize(buf), lm1)
        self.assertEqual(LeanMinHash.deserialize(buf[size:]), lm2)

    def test_deserialize(self):
        m1 = MinHash(10, 1, hashfunc=fake_hash_func)
        m1.update(123)
        lm1 = LeanMinHash(m1)
        buf = bytearray(lm1.bytesize())
        lm1.serialize(buf)

        # Test if we get back the exact same LeanMinHash objects after
        # deserializing from bytes
        lm1d = LeanMinHash.deserialize(buf)
        self.assertEqual(lm1d.seed, lm1.seed)
        self.assertEqual(len(lm1d.hashvalues), len(lm1.hashvalues))
        self.assertTrue(all(hvd == hv for hv, hvd in zip(lm1.hashvalues, lm1d.hashvalues)))

    def test_deserialize_byteorder(self):
        for byteorder in "@=<>!":
            m1 = MinHash(10, 1, hashfunc=fake_hash_func)
            m1.update(123)
            lm1 = LeanMinHash(m1)
            buf = bytearray(lm1.bytesize(byteorder))
            lm1.serialize(buf, byteorder)

            # Test if we get back the exact same LeanMinHash objects after
            # deserializing from bytes
            lm1d = LeanMinHash.deserialize(buf, byteorder)
            self.assertEqual(lm1d.seed, lm1.seed)
            self.assertEqual(len(lm1d.hashvalues), len(lm1.hashvalues))
            self.assertTrue(all(hvd == hv for hv, hvd in zip(lm1.hashvalues, lm1d.hashvalues)))

    def test_pickle(self):
        m = MinHash(4, 1, hashfunc=fake_hash_func)
        m.update(123)
        m.update(45)
        lm = LeanMinHash(m)

        p = pickle.loads(pickle.dumps(lm))
        self.assertEqual(p.seed, lm.seed)
        self.assertTrue(np.array_equal(p.hashvalues, lm.hashvalues))

    def test_eq(self):
        m1 = MinHash(4, 1, hashfunc=fake_hash_func)
        m2 = MinHash(4, 1, hashfunc=fake_hash_func)
        m3 = MinHash(4, 2, hashfunc=fake_hash_func)
        m4 = MinHash(8, 1, hashfunc=fake_hash_func)
        m5 = MinHash(4, 1, hashfunc=fake_hash_func)
        m1.update(11)
        m2.update(12)
        m3.update(11)
        m4.update(11)
        m5.update(11)
        lm1 = LeanMinHash(m1)
        lm2 = LeanMinHash(m2)
        lm3 = LeanMinHash(m3)
        lm4 = LeanMinHash(m4)
        lm5 = LeanMinHash(m5)
        self.assertNotEqual(lm1, lm2)
        self.assertNotEqual(lm1, lm3)
        self.assertNotEqual(lm1, lm4)
        self.assertEqual(lm1, lm5)

        m1.update(12)
        m2.update(11)
        lm1 = LeanMinHash(m1)
        lm2 = LeanMinHash(m2)
        self.assertEqual(lm1, lm2)

    def test_count(self):
        m = MinHash(hashfunc=fake_hash_func)
        m.update(11)
        m.update(123)
        m.update(92)
        m.update(98)
        m.update(123218)
        m.update(32)
        lm = LeanMinHash(m)
        c = lm.count()
        self.assertGreaterEqual(c, 0)

    def test_hash(self):
        m = MinHash(hashfunc=fake_hash_func)
        m.update(11)
        m.update(123)
        m.update(92)
        m.update(98)
        m.update(123218)
        m.update(32)
        lm1 = LeanMinHash(m)
        lm2 = LeanMinHash(m)
        self.assertEqual(hash(lm1), hash(lm2))
        m.update(444)
        lm3 = LeanMinHash(m)
        self.assertNotEqual(hash(lm1), hash(lm3))
        d = dict()
        d[lm1] = True
        self.assertTrue(d[lm2])

    def test_serialize_multibyte_buffer(self):
        for scheme in ("legacy", "affine32", "affine64"):
            lm = LeanMinHash(seed=1, hashvalues=[1, 2, 3, 4], scheme=scheme)
            for byteorder in "@=<>!":
                size = lm.bytesize(byteorder)
                expected = bytearray(size)
                lm.serialize(expected, byteorder)
                for kind in ("array", "memoryview", "bytearray"):
                    with self.subTest(scheme=scheme, byteorder=byteorder, kind=kind):
                        itemsize = array("I").itemsize
                        backing = array("I", [0] * ((size + itemsize - 1) // itemsize))
                        buf = backing if kind == "array" else memoryview(backing)
                        if kind == "bytearray":
                            buf = bytearray(size)
                        lm.serialize(buf, byteorder)
                        self.assertEqual(memoryview(buf).cast("B")[:size], expected)
                        restored = LeanMinHash.deserialize(buf, byteorder)
                        self.assertEqual(restored, lm)

    def test_serialize_insufficient_buffer_bytes(self):
        for scheme in ("legacy", "affine32", "affine64"):
            lm = LeanMinHash(seed=1, hashvalues=[1, 2, 3, 4], scheme=scheme)
            for byteorder in "@=<>!":
                size = lm.bytesize(byteorder)
                for kind in ("array", "memoryview", "bytearray"):
                    with self.subTest(scheme=scheme, byteorder=byteorder, kind=kind):
                        backing = array("I", [0] * ((size - 1) // array("I").itemsize))
                        buf = backing if kind == "array" else memoryview(backing)
                        if kind == "bytearray":
                            buf = bytearray(size - 1)
                        before = bytes(buf)
                        with self.assertRaisesRegex(ValueError, "not have enough space"):
                            lm.serialize(buf, byteorder)
                        self.assertEqual(bytes(buf), before)

    def test_serialize_matches_struct_format_bit_for_bit(self):
        for scheme, fmt_char in (("legacy", "I"), ("affine32", "I"), ("affine64", "Q")):
            m = MinHash(num_perm=32, seed=42, scheme=scheme)
            m.update_batch([f"tok-{i}".encode() for i in range(25)])
            lm = LeanMinHash(m)
            for byteorder in "@=<>!":
                with self.subTest(scheme=scheme, byteorder=byteorder):
                    expected = bytearray(lm.bytesize(byteorder))
                    if scheme == "legacy":
                        struct.pack_into(f"{byteorder}qi32{fmt_char}", expected, 0, m.seed, 32, *m.hashvalues)
                    else:
                        code = 1 if scheme == "affine32" else 2
                        struct.pack_into(f"{byteorder}qiB32{fmt_char}", expected, 0, m.seed, -32, code, *m.hashvalues)
                    actual = bytearray(b"\xff" * lm.bytesize(byteorder))
                    lm.serialize(actual, byteorder)
                    self.assertEqual(actual, expected)
                    # Deserialized hashvalues must be writable and detached from the source buffer.
                    restored = LeanMinHash.deserialize(bytes(actual), byteorder)
                    self.assertEqual(restored, lm)
                    restored.hashvalues[0] ^= 1
                    self.assertNotEqual(restored, lm)

    def test_serialize_empty_legacy_and_truncated_deserialize(self):
        lm = LeanMinHash(seed=7, hashvalues=[], scheme="legacy")
        for byteorder in "@=<>!":
            buf = bytearray(lm.bytesize(byteorder))
            lm.serialize(buf, byteorder)
            restored = LeanMinHash.deserialize(buf, byteorder)
            self.assertEqual(restored, lm)
            self.assertEqual(restored.hashvalues.dtype, np.uint64)
            with self.assertRaises(struct.error):
                LeanMinHash.deserialize(buf[:-1], byteorder)

        m = MinHash(num_perm=4, seed=7, scheme="affine32")
        m.update(b"a")
        lm4 = LeanMinHash(m)
        buf4 = bytearray(lm4.bytesize("<"))
        lm4.serialize(buf4, "<")
        with self.assertRaises(ValueError):
            LeanMinHash.deserialize(buf4[:-1], "<")

    def test_serialize_strided_hashvalues_and_readonly_rejection(self):
        m = MinHash(num_perm=16, seed=1, scheme="affine32")
        m.update_batch([b"a", b"b"])
        lm = LeanMinHash(m)
        strided = np.repeat(lm.hashvalues, 2)[::2]
        lm_strided = LeanMinHash(seed=1, hashvalues=strided, scheme="affine32")
        self.assertEqual(lm_strided, lm)
        buf = bytearray(lm.bytesize("<"))
        lm_strided.serialize(buf, "<")
        self.assertEqual(LeanMinHash.deserialize(buf, "<"), lm)
        with self.assertRaises(TypeError):
            lm.serialize(bytes(buf), "<")


if __name__ == "__main__":
    unittest.main()

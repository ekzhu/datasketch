import pickle
import struct
import unittest
import warnings
from unittest.mock import patch

import numpy as np

from datasketch.hyperloglog import HyperLogLog, HyperLogLogPlusPlus
from test.utils import fake_hash_func


class TestHyperLogLog(unittest.TestCase):
    _class = HyperLogLog

    def test_init(self):
        h = self._class(4, hashfunc=fake_hash_func)
        self.assertEqual(h.m, 1 << 4)
        self.assertEqual(len(h.reg), h.m)
        self.assertTrue(all(i == 0 for i in h.reg))

    def test_init_from_reg(self):
        reg = np.array([1 for _ in range(1 << 4)], dtype=np.int8)
        h = self._class(reg=reg, hashfunc=fake_hash_func)
        self.assertEqual(h.p, 4)
        h2 = self._class(p=4, hashfunc=fake_hash_func)
        self.assertEqual(h.p, h2.p)

    def test_init_from_multidimensional_reg(self):
        for shape in [(4, 4), (16, 1), (1, 16)]:
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                self._class(reg=np.zeros(shape, dtype=np.int8), hashfunc=fake_hash_func)

    def test_init_rejects_invalid_p_before_allocation(self):
        with patch("datasketch.hyperloglog.np.zeros", wraps=np.zeros) as mock_zeros:
            for p in (-1, 0, 3, 17, 40, 255, 10**6):
                with (
                    self.subTest(p=p),
                    self.assertRaisesRegex(ValueError, r"should be in range \[4 : 16\]"),
                ):
                    self._class(p=p)
            for p in (False, True, 8.0, 8.5, float("nan"), float("inf"), "8", None):
                with self.subTest(p=p), self.assertRaisesRegex(ValueError, "integer"):
                    self._class(p=p)
            with self.assertRaisesRegex(ValueError, "callable"):
                self._class(p=8, hashfunc="not-callable")
            mock_zeros.assert_not_called()

    def test_init_accepts_narrow_numpy_int_p_without_overflow(self):
        for p in (np.int8(4), np.int8(8), np.uint8(8), np.uint8(16), np.int64(8)):
            with self.subTest(p=p), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                h = self._class(p=p)
            self.assertEqual(caught, [])
            self.assertIs(type(h.p), int)
            self.assertIs(type(h.m), int)
            self.assertEqual(h.p, int(p))
            self.assertEqual(h.m, 1 << int(p))
            self.assertEqual(len(h.reg), h.m)
            h.update(b"item")
            self.assertGreater(h.count(), 0)

    def test_init_from_empty_and_out_of_range_reg(self):
        for size in (0, 3, 6):
            with (
                self.subTest(size=size),
                self.assertRaisesRegex(ValueError, "power of 2"),
            ):
                self._class(reg=np.zeros(size, dtype=np.int8), hashfunc=fake_hash_func)
        for size in (1, 8, 1 << 17):
            with (
                self.subTest(size=size),
                self.assertRaisesRegex(ValueError, r"should be in range \[4 : 16\]"),
            ):
                self._class(reg=np.zeros(size, dtype=np.int8), hashfunc=fake_hash_func)
        # p is ignored when reg is provided.
        h = self._class(p=-1, reg=np.zeros(1 << 4, dtype=np.int8), hashfunc=fake_hash_func)
        self.assertEqual(h.p, 4)

    def test_deserialize_and_unpickle_reject_invalid_p_before_allocation(self):
        with patch("datasketch.hyperloglog.np.zeros", wraps=np.zeros) as mock_zeros:
            for p in (0, 3, 17, 40, 255):
                payload = bytes([p])
                with (
                    self.subTest(mode="deserialize", p=p),
                    self.assertRaisesRegex(ValueError, r"should be in range \[4 : 16\]"),
                ):
                    self._class.deserialize(payload)
                with (
                    self.subTest(mode="setstate", p=p),
                    self.assertRaisesRegex(ValueError, r"should be in range \[4 : 16\]"),
                ):
                    restored = self._class.__new__(self._class)
                    restored.__setstate__(payload)
            mock_zeros.assert_not_called()

    def test_count_from_unsigned_reg(self):
        original = self._class(p=10)
        for value in range(10000):
            original.update(str(value).encode())

        reg = np.frombuffer(original.digest().tobytes(), dtype=np.uint8)
        restored = self._class(reg=reg)

        self.assertEqual(restored.count(), original.count())
        self.assertEqual(reg.dtype, np.uint8)
        np.testing.assert_array_equal(reg, original.reg)

    def test_is_empty(self):
        h = self._class()
        self.assertTrue(h.is_empty())

    def test_update(self):
        h = self._class(4, hashfunc=fake_hash_func)
        h.update(0b00011111)
        self.assertEqual(h.reg[0b1111], self._class._hash_range_bit - 4)
        h.update(0xFFFFFFF1)
        self.assertEqual(h.reg[1], 1)
        h.update(0x000000F5)
        self.assertEqual(h.reg[5], self._class._hash_range_bit - 4 - 3)

    def test_update_batch_matches_update(self):
        values = [b"apple", b"pear", b"apple", b"banana", b"cherry", b"pear"]
        expected = self._class(p=8)
        for v in values:
            expected.update(v)

        batch = self._class(p=8)
        batch.update_batch(iter(values))
        self.assertEqual(batch, expected)
        np.testing.assert_array_equal(batch.reg, expected.reg)
        self.assertEqual(batch.count(), expected.count())

        more = [b"date", b"apple", b"elderberry"]
        for v in more:
            expected.update(v)
        batch.update_batch(v for v in more)
        self.assertEqual(batch, expected)
        np.testing.assert_array_equal(batch.reg, expected.reg)

    def test_update_batch_custom_hashfunc(self):
        high_bit_val = (1 << self._class._hash_range_bit) - 0xF
        values = [0b00011111, high_bit_val, 0x000000F5, 0b00011111, 0x00000005]
        expected = self._class(4, hashfunc=fake_hash_func)
        for v in values:
            expected.update(v)

        batch = self._class(4, hashfunc=fake_hash_func)
        batch.update_batch(iter(values))
        self.assertEqual(batch, expected)
        np.testing.assert_array_equal(batch.reg, expected.reg)

    def test_update_batch_empty_iterable(self):
        empty = self._class(4)
        empty.update_batch([])
        empty.update_batch(iter(()))
        self.assertTrue(empty.is_empty())

        populated = self._class(4)
        populated.update(b"apple")
        before = populated.digest()
        populated.update_batch([])
        populated.update_batch(iter(()))
        np.testing.assert_array_equal(populated.reg, before)

    def test_update_batch_error_leaves_registers_unchanged(self):
        h = self._class(4, hashfunc=fake_hash_func)
        h.update(0b00011111)
        before = h.digest()
        overflow = 1 << self._class._hash_range_bit
        with self.assertRaises(ValueError):
            h.update_batch(iter([0x000000F5, overflow, 0x000000A7]))
        np.testing.assert_array_equal(h.reg, before)

        def failing_hash(value):
            if value == "bad":
                raise RuntimeError("boom")
            return fake_hash_func(value)

        h2 = self._class(4, hashfunc=failing_hash)
        h2.update(0b00011111)
        before2 = h2.digest()
        with self.assertRaisesRegex(RuntimeError, "boom"):
            h2.update_batch(iter([0x000000F5, "bad"]))
        np.testing.assert_array_equal(h2.reg, before2)

    def test_update_batch_vectorized_matches_update_across_precisions(self):
        rng = np.random.RandomState(42)
        values = [f"item-{i}".encode("ascii") for i in range(2500)]
        for p in (4, 8, 11, 14, 16):
            with self.subTest(p=p):
                expected = self._class(p=p)
                for v in values:
                    expected.update(v)
                actual = self._class(p=p)
                actual.update_batch(iter(values))
                self.assertEqual(actual, expected)
                np.testing.assert_array_equal(actual.reg, expected.reg)
                self.assertEqual(actual.count(), expected.count())

        # Verify large batches do not overflow or wrap on imported uint8 registers.
        reg_u8 = np.full(1 << 6, 3, dtype=np.uint8)
        actual_u8 = self._class(reg=reg_u8, hashfunc=fake_hash_func)
        expected_u8 = self._class(reg=reg_u8.copy(), hashfunc=fake_hash_func)
        batch_ints = rng.randint(0, 1 << self._class._hash_range_bit, size=1000, dtype=np.uint64)
        # Feed Python ints for update() and uint64 array for update_batch().
        for v in batch_ints.tolist():
            expected_u8.update(v)
        actual_u8.update_batch(batch_ints)
        self.assertIs(actual_u8.reg, reg_u8)
        self.assertEqual(actual_u8.reg.dtype, np.uint8)
        np.testing.assert_array_equal(actual_u8.reg, expected_u8.reg)

    def test_update_batch_64bit_high_bits_and_large_chunk_errors(self):
        # Exercise shifted values above 2**53 (p < 11) and near 2**width - 1, plus overflow/negative/type errors.
        width = self._class._hash_range_bit
        half = 1 << (width - 1)
        rng = np.random.RandomState(7)
        high_vals = [
            0,
            1,
            half - 1,
            half,
            (1 << width) - 1,
            *(int(x) for x in rng.randint(0, half, size=300, dtype=np.uint64)),
            *(half + int(x) for x in rng.randint(0, half - 1, size=300, dtype=np.uint64)),
        ]
        for p in (4, 10, 11, 14):
            with self.subTest(p=p):
                expected = self._class(p=p, hashfunc=fake_hash_func)
                for v in high_vals:
                    expected.update(v)
                actual = self._class(p=p, hashfunc=fake_hash_func)
                actual.update_batch(high_vals)
                np.testing.assert_array_equal(actual.reg, expected.reg)

        # Overflow >= 2**width and negative <= -2**63 in the object-promoted NumPy path.
        if width == 64:
            h = self._class(p=6, hashfunc=fake_hash_func)
            h.update(0b00011111)
            before = h.digest()
            with self.assertRaisesRegex(ValueError, "overflow"):
                h.update_batch([*range(100), 1 << width])
            np.testing.assert_array_equal(h.reg, before)
            with self.assertRaisesRegex(ValueError, "unsigned 64-bit integer"):
                h.update_batch([*range(100), -(1 << width)])
            np.testing.assert_array_equal(h.reg, before)

        # Mid-stream TypeError on default sha1 hashfunc leaves registers untouched.
        h_def = self._class(p=6)
        h_def.update(b"seed")
        before_def = h_def.digest()
        with self.assertRaises(TypeError):
            h_def.update_batch([*[f"ok-{i}".encode("ascii") for i in range(100)], "not-bytes"])
        np.testing.assert_array_equal(h_def.reg, before_def)

        # Float hash outputs raise TypeError without mutating registers.
        h_flt = self._class(p=4, hashfunc=lambda x: 1.5)
        before_flt = h_flt.digest()
        with self.assertRaises(TypeError):
            h_flt.update_batch(range(100))
        np.testing.assert_array_equal(h_flt.reg, before_flt)

    def test_reject_signed_hash_values(self):
        # Like mmh3.hash(), which returns a signed integer by default.
        width = self._class._hash_range_bit
        for value in (-1, -5, -(1 << (width - 1))):
            h = self._class(4, hashfunc=fake_hash_func)
            h.update(0b00011111)
            before = h.digest()
            with self.assertRaisesRegex(ValueError, "unsigned %d-bit integer" % width):
                h.update(value)
            with self.assertRaisesRegex(ValueError, "unsigned %d-bit integer" % width):
                h.update_batch([0x000000F5, value])
            np.testing.assert_array_equal(h.reg, before)
            # The same bits as an unsigned value are fine.
            h.update(value & ((1 << width) - 1))

    def test_update_batch_preserves_writable_unsigned_reg(self):
        reg = np.zeros(1 << 4, dtype=np.uint8)
        h = self._class(reg=reg, hashfunc=fake_hash_func)
        h.update_batch([0b00011111, 0x000000F5])
        self.assertIs(h.reg, reg)
        self.assertEqual(h.reg.dtype, np.uint8)
        self.assertEqual(h.reg[0b1111], self._class._hash_range_bit - 4)
        self.assertEqual(h.reg[5], self._class._hash_range_bit - 4 - 3)

    def test_update_batch_readonly_reg(self):
        reg = np.zeros(1 << 4, dtype=np.int8)
        reg.setflags(write=False)
        h = self._class(reg=reg, hashfunc=fake_hash_func)
        h.update_batch([])
        with self.assertRaises(ValueError):
            h.update_batch([0b00011111])
        self.assertTrue(h.is_empty())

    def test_merge(self):
        h1 = self._class(4, hashfunc=fake_hash_func)
        h2 = self._class(4, hashfunc=fake_hash_func)
        h1.update(0b00011111)
        h2.update(0xFFFFFFF1)
        h1.merge(h2)
        self.assertEqual(h1.reg[0b1111], self._class._hash_range_bit - 4)
        self.assertEqual(h1.reg[1], 1)

    def test_merge_and_union_reject_different_hash_widths(self):
        other_class = HyperLogLog if self._class is HyperLogLogPlusPlus else HyperLogLogPlusPlus
        h1 = self._class(4, hashfunc=fake_hash_func)
        h2 = other_class(4, hashfunc=fake_hash_func)
        h1.update(0b00011111)
        h2.update(0x000000F5)
        before = h1.digest()
        with self.assertRaisesRegex(ValueError, "hash widths"):
            h1.merge(h2)
        np.testing.assert_array_equal(h1.reg, before)
        for sketches in ((h1, h2), (h2, h1), (h2, h2)):
            with self.subTest(sketches=sketches), self.assertRaisesRegex(ValueError, "hash widths"):
                self._class.union(*sketches)

    def test_count(self):
        h = self._class(4, hashfunc=fake_hash_func)
        h.update(0b00011111)
        h.update(0xFFFFFFF1)
        h.update(0xFFFFFFF5)
        # We can't really verify the correctness here, just to make sure
        # no syntax error
        # See benchmarks for the accuracy of the cardinality estimation.
        h.count()

    def test_serialize(self):
        h = self._class(4, hashfunc=fake_hash_func)
        buf = bytearray(h.bytesize())
        h.serialize(buf)
        self.assertEqual(h.p, struct.unpack_from("B", bytes(buf), 0)[0])

    def test_serialize_multibyte_buffer(self):
        h = self._class(4, hashfunc=fake_hash_func)
        h.update(123)
        h.update(0xFFFFFFF1)
        size = h.bytesize()
        expected = bytearray(size)
        h.serialize(expected)
        # 17 bytes for p=4 fit in five 4-byte items, which is fewer than 17 items.
        buf = np.zeros((size + 3) // 4, dtype=np.uint32)
        h.serialize(buf)
        self.assertEqual(memoryview(buf).cast("B")[:size], expected)
        hd = self._class.deserialize(buf)
        self.assertEqual(hd, h)
        with self.assertRaises(ValueError):
            h.serialize(np.zeros(size // 4, dtype=np.uint32))

    def test_serialized_format(self):
        # One byte for p and one for each register, readable by all versions.
        rng = np.random.RandomState(1)
        for p in (4, 8, 16):
            reg = rng.randint(0, self._class._hash_range_bit - p + 2, 1 << p)
            expected = bytes([p, *reg.tolist()])
            spread = np.zeros(2 << p, dtype=np.int8)
            spread[::2] = reg
            for name, registers in {
                "int8": reg.astype(np.int8),
                "uint8": reg.astype(np.uint8),
                "int64": reg.astype(np.int64),
                "not contiguous": spread[::2],
            }.items():
                with self.subTest(p=p, registers=name):
                    h = self._class(reg=registers)
                    buf = bytearray(b"\xff" * (h.bytesize() + 3))
                    h.serialize(buf)
                    self.assertEqual(bytes(buf), expected + b"\xff" * 3)
                    for source in (buf, bytes(buf), memoryview(buf)):
                        hd = self._class.deserialize(source)
                        self.assertEqual(hd.reg.dtype, np.int8)
                        np.testing.assert_array_equal(hd.reg, reg)
                    # The sketch has its own registers and can be updated.
                    hd.update(b"apple")
                    self.assertEqual(bytes(buf), expected + b"\xff" * 3)

    def test_serialize_rejects_bad_buffers_and_registers(self):
        h = self._class(4)
        with self.assertRaises(TypeError):
            h.serialize(bytes(h.bytesize()))
        buf = bytearray(h.bytesize())
        h.serialize(buf)
        with self.assertRaises(struct.error):
            self._class.deserialize(buf[:-1])
        buf[3] = 200
        with self.assertRaises((ValueError, OverflowError)):
            self._class.deserialize(buf)
        before = bytes(buf)
        for value in (-1, 256):
            reg = np.zeros(16, dtype=np.int64)
            reg[5] = value
            with self.subTest(value=value), self.assertRaises((ValueError, struct.error)):
                self._class(reg=reg).serialize(buf)
            self.assertEqual(bytes(buf), before)

    def test_serialize_rejects_unsigned_registers_above_127(self):
        for value in (128, 255):
            h = self._class(reg=np.full(16, value, dtype=np.uint8))
            buf = bytearray(b"\x5a" * h.bytesize())
            with self.subTest(value=value):
                before = bytes(buf)
                with self.assertRaisesRegex(ValueError, r"\[0, 127\]"):
                    h.serialize(buf)
                self.assertEqual(bytes(buf), before)

    def test_deserialize(self):
        h = self._class(4, hashfunc=fake_hash_func)
        h.update(123)
        h.update(33)
        h.update(12)
        h.update(0xFFFFFFF1)
        buf = bytearray(h.bytesize())
        h.serialize(buf)
        hd = self._class.deserialize(buf)
        self.assertEqual(hd.p, h.p)
        self.assertEqual(hd.m, h.m)
        self.assertTrue(all(i == j for i, j in zip(h.reg, hd.reg)))

    def test_pickle(self):
        h = self._class(4, hashfunc=fake_hash_func)
        h.update(123)
        h.update(33)
        h.update(12)
        h.update(0xFFFFFF1)
        p = pickle.loads(pickle.dumps(h))
        self.assertEqual(p.m, h.m)
        self.assertEqual(p.p, h.p)
        self.assertTrue(np.array_equal(p.reg, h.reg))

    def test_pickle_keeps_hashfunc(self):
        h = self._class(4, hashfunc=fake_hash_func)
        h.update(17)
        p = pickle.loads(pickle.dumps(h))
        self.assertIs(p.hashfunc, fake_hash_func)
        h.update(23)
        p.update(23)
        self.assertTrue(np.array_equal(p.reg, h.reg))

    def test_pickle_default_hashfunc(self):
        h = self._class(4)
        h.update(b"apple")
        # The state stays the buffer alone, as in earlier versions.
        self.assertIsInstance(h.__getstate__(), bytearray)
        p = pickle.loads(pickle.dumps(h))
        self.assertIs(p.hashfunc, h.hashfunc)
        self.assertTrue(np.array_equal(p.reg, h.reg))

    def test_unpickle_buffer_state(self):
        # Earlier versions pickled only the buffer.
        h = self._class(4)
        h.update(b"apple")
        buf = bytearray(h.bytesize())
        h.serialize(buf)
        p = self._class.__new__(self._class)
        p.__setstate__(buf)
        self.assertEqual(p.p, h.p)
        self.assertIs(p.hashfunc, h.hashfunc)
        self.assertTrue(np.array_equal(p.reg, h.reg))

    def test_union(self):
        h1 = self._class(4, hashfunc=fake_hash_func)
        h2 = self._class(4, hashfunc=fake_hash_func)
        h3 = self._class(4, hashfunc=fake_hash_func)
        h1.update(0b00011111)
        h2.update(0xFFFFFFF1)
        h3.update(0x000000F5)
        h = self._class.union(h1, h2, h3)
        self.assertEqual(h.reg[0b1111], self._class._hash_range_bit - 4)
        self.assertEqual(h.reg[1], 1)
        self.assertEqual(h.reg[5], self._class._hash_range_bit - 4 - 3)
        self.assertIs(h.hashfunc, fake_hash_func)
        h.update(0x000000A7)

    def test_eq(self):
        h1 = self._class(4, hashfunc=fake_hash_func)
        h2 = self._class(4, hashfunc=fake_hash_func)
        h3 = self._class(4, hashfunc=fake_hash_func)
        h4 = self._class(8, hashfunc=fake_hash_func)
        h1.update(0b00011111)
        h2.update(0xFFFFFFF1)
        h3.update(0b00011111)
        h4.update(0b00011111)
        self.assertNotEqual(h1, h2)
        self.assertEqual(h1, h3)
        self.assertNotEqual(h1, h4)

    def test_copy(self):
        h1 = self._class(4, hashfunc=fake_hash_func)
        h1.update(0b00011111)
        h2 = h1.copy()
        self.assertEqual(h1, h2)
        self.assertEqual(h1.hashfunc, h2.hashfunc)


class TestHyperLogLogSpecific(unittest.TestCase):
    def test_hyperloglog_large_card_est(self):
        reg = np.array([27 for i in range(1 << 4)], dtype=np.int8)
        with patch.object(HyperLogLog, "_largerange_correction") as mock_method:
            mock_method.return_value = 0
            h = HyperLogLog(reg=reg)
            h.count()
        self.assertTrue(mock_method.called)

    def test_hyperloglog_small_card_est(self):
        # Linear counting is only used when at least one register is zero.
        reg = np.array([1 for i in range(1 << 4)], dtype=np.int8)
        reg[0] = 0
        with patch.object(HyperLogLog, "_linearcounting") as mock_method:
            mock_method.return_value = 0
            h = HyperLogLog(reg=reg)
            h.count()
        self.assertTrue(mock_method.called)

    def test_hyperloglog_small_range_no_zero_register(self):
        # The raw estimate is at or below 2.5 * m but no register is zero, so
        # linear counting must be skipped and the raw estimate returned.
        reg = np.ones(1 << 4, dtype=np.int8)
        h = HyperLogLog(reg=reg)
        raw = h.alpha * float(h.m**2) / np.sum(2.0 ** (-h.reg))
        self.assertLessEqual(raw, 2.5 * h.m)
        with patch.object(HyperLogLog, "_linearcounting") as mock_method:
            result = h.count()
        self.assertFalse(mock_method.called)
        self.assertAlmostEqual(result, raw)

    def test_hyperloglog_small_range_no_zero_register_natural_data(self):
        # With p=4 and 34 distinct items (default hash function) every register
        # is non-zero while the raw estimate is below 2.5 * m.
        h = HyperLogLog(p=4)
        for i in range(34):
            h.update(("4-59-%d" % i).encode())
        self.assertEqual(np.count_nonzero(h.reg), h.m)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = h.count()
        self.assertGreater(result, 0)
        self.assertLessEqual(result, 2.5 * h.m)


class TestHyperLogLogPlusPlus(TestHyperLogLog):
    _class = HyperLogLogPlusPlus

    def test_update(self):
        h = self._class(4, hashfunc=fake_hash_func)
        h.update(0b00011111)
        self.assertEqual(h.reg[0b1111], self._class._hash_range_bit - 4)
        h.update(0xFFFFFFFFFFFFFFF1)
        self.assertEqual(h.reg[1], 1)
        h.update(0x000000F5)
        self.assertEqual(h.reg[5], self._class._hash_range_bit - 4 - 3)

    def test_merge(self):
        h1 = self._class(4, hashfunc=fake_hash_func)
        h2 = self._class(4, hashfunc=fake_hash_func)
        h1.update(0b00011111)
        h2.update(0xFFFFFFFFFFFFFFF1)
        h1.merge(h2)
        self.assertEqual(h1.reg[0b1111], self._class._hash_range_bit - 4)
        self.assertEqual(h1.reg[1], 1)

    def test_union(self):
        h1 = self._class(4, hashfunc=fake_hash_func)
        h2 = self._class(4, hashfunc=fake_hash_func)
        h3 = self._class(4, hashfunc=fake_hash_func)
        h1.update(0b00011111)
        h2.update(0xFFFFFFFFFFFFFFF1)
        h3.update(0x000000F5)
        h = self._class.union(h1, h2, h3)
        self.assertEqual(h.reg[0b1111], self._class._hash_range_bit - 4)
        self.assertEqual(h.reg[1], 1)
        self.assertEqual(h.reg[5], self._class._hash_range_bit - 4 - 3)
        self.assertIs(h.hashfunc, fake_hash_func)
        h.update(0x000000A7)


if __name__ == "__main__":
    unittest.main()

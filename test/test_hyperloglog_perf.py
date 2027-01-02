from __future__ import annotations

import math
import pickle
import struct
from unittest.mock import patch

import numpy as np
import pytest

from datasketch import HyperLogLog, HyperLogLogPlusPlus
from datasketch.hyperloglog_const import _bias, _raw_estimate


def _int_hash32(x: int) -> int:
    return (x * 2654435761) & 0xFFFFFFFF


def _int_hash64(x: int) -> int:
    return (x * 11400714819323198485) & 0xFFFFFFFFFFFFFFFF


@pytest.mark.parametrize("cls", [HyperLogLog, HyperLogLogPlusPlus])
@pytest.mark.parametrize("p", [4, 8, 12])
def test_union_streaming_matches_sequential_merge(cls, p):
    rng = np.random.RandomState(100 + p)
    max_rank = cls._hash_range_bit - p + 1
    sketches = [cls(p=p) for _ in range(25)]
    for h in sketches:
        h.reg = rng.randint(0, max_rank, size=1 << p, dtype=np.int8)

    expected = sketches[0].copy()
    for other in sketches[1:]:
        expected.merge(other)

    unioned = cls.union(*sketches)
    assert unioned == expected
    assert unioned.reg.dtype == np.int8
    # Mutating the union must not mutate any input sketch.
    orig_first = sketches[0].digest()
    unioned.reg[0] ^= 1
    np.testing.assert_array_equal(sketches[0].reg, orig_first)


def test_union_mixed_dtypes_and_noncontiguous():
    rng = np.random.RandomState(7)
    base = rng.randint(0, 20, size=32, dtype=np.int8)
    h1 = HyperLogLog(reg=base.astype(np.int8))
    spread = np.zeros(64, dtype=np.uint8)
    spread[::2] = rng.randint(0, 120, size=32, dtype=np.uint8)
    h2 = HyperLogLog(reg=spread[::2])
    h3 = HyperLogLog(reg=rng.randint(0, 25, size=32, dtype=np.int64))

    expected = np.maximum(np.maximum(h1.reg, h2.reg), h3.reg)
    u = HyperLogLog.union(h1, h2, h3)
    np.testing.assert_array_equal(u.reg, expected)


def test_merge_inplace_and_dtype_promotion():
    rng = np.random.RandomState(11)
    a = HyperLogLog(reg=rng.randint(0, 10, size=16, dtype=np.int8))
    b = HyperLogLog(reg=rng.randint(0, 15, size=16, dtype=np.int8))
    reg_ref = a.reg
    expected = np.maximum(a.reg, b.reg)
    a.merge(b)
    assert a.reg is reg_ref
    np.testing.assert_array_equal(a.reg, expected)

    # Different dtype must safely promote instead of overflowing int8.
    c = HyperLogLog(reg=np.full(16, 5, dtype=np.int8))
    d = HyperLogLog(reg=np.full(16, 200, dtype=np.uint8))
    c.merge(d)
    assert c.reg.dtype == np.result_type(np.int8, np.uint8)
    np.testing.assert_array_equal(c.reg, np.full(16, 200, dtype=c.reg.dtype))

    # Read-only register must fall back to allocating a new array.
    ro_arr = np.full(16, 3, dtype=np.int8)
    ro_arr.flags.writeable = False
    e = HyperLogLog(reg=ro_arr)
    f = HyperLogLog(reg=np.full(16, 7, dtype=np.int8))
    e.merge(f)
    np.testing.assert_array_equal(e.reg, np.full(16, 7, dtype=np.int8))


@pytest.mark.parametrize("cls", [HyperLogLog, HyperLogLogPlusPlus])
@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int64, np.uint64])
def test_count_matches_float64_power_reference(cls, dtype):
    rng = np.random.RandomState(42)
    p = 10
    max_rank = cls._hash_range_bit - p + 1
    reg = rng.randint(0, max_rank, size=1 << p, dtype=dtype)
    h = cls(reg=reg)

    raw_e = h.alpha * float(h.m**2) / np.sum(2.0 ** (-reg.astype(np.float64)))
    got = h.count()
    if cls is HyperLogLogPlusPlus and raw_e <= 5 * h.m:
        nn = np.argsort((raw_e - _raw_estimate[p - 4]) ** 2)[:6]
        expected = raw_e - float(np.mean(_bias[p - 4][nn]))
    else:
        expected = raw_e
    assert math.isclose(got, expected, rel_tol=1e-14, abs_tol=0.0)


def test_count_handles_out_of_ldexp_range_registers():
    # Negative registers and very large registers fall back to float64 pow.
    reg_neg = np.array([-2, 1, 2, 3] + [1] * 12, dtype=np.int8)
    h_neg = HyperLogLog(reg=reg_neg)
    expected_neg = h_neg.alpha * float(h_neg.m**2) / np.sum(2.0 ** (-reg_neg.astype(np.float64)))
    assert math.isclose(h_neg.count(), expected_neg, rel_tol=1e-14)

    reg_big = np.array([2000, 1, 2, 3] + [1] * 12, dtype=np.int64)
    h_big = HyperLogLog(reg=reg_big)
    expected_big = h_big.alpha * float(h_big.m**2) / np.sum(2.0 ** (-reg_big.astype(np.float64)))
    assert math.isclose(h_big.count(), expected_big, rel_tol=1e-14)


@pytest.mark.parametrize("p", range(4, 17))
def test_hllpp_estimate_bias_exact_match_across_all_precisions(p):
    h = HyperLogLogPlusPlus(p=p)
    est = _raw_estimate[p - 4]
    bias = _bias[p - 4]
    probes = [
        float(est[0]),
        float(est[-1]),
        float(est[len(est) // 2]),
        float(est[0]) + 0.1,
        float(est[-1]) - 0.1,
        float(est[len(est) // 2]) + 1e-6,
    ]
    probes.extend(np.linspace(float(est[0]), float(est[-1]) * 1.05, 40).tolist())
    for e in probes:
        nn = np.argsort((e - est) ** 2)[:6]
        expected = float(np.mean(bias[nn]))
        got = h._estimate_bias(e, p)
        assert math.isclose(got, expected, rel_tol=1e-14, abs_tol=1e-14)


@pytest.mark.parametrize("cls", [HyperLogLog, HyperLogLogPlusPlus])
def test_serialize_deserialize_and_pickle_no_zeros_alloc(cls):
    rng = np.random.RandomState(99)
    p = 12
    h = cls(p=p)
    h.reg = rng.randint(0, 30, size=1 << p, dtype=np.int8)
    buf = bytearray(h.bytesize())
    h.serialize(buf)
    assert buf[0] == p
    assert bytes(buf[1:]) == h.reg.tobytes()

    with patch("datasketch.hyperloglog.np.zeros", wraps=np.zeros) as mock_zeros:
        hd = cls.deserialize(buf)
        hp = pickle.loads(pickle.dumps(h))
    mock_zeros.assert_not_called()
    assert hd == h
    assert hp == h
    assert hd.reg.dtype == np.int8
    assert hp.reg.dtype == np.int8
    assert hp.hashfunc is h.hashfunc


def test_serialize_deserialize_edge_cases():
    h = HyperLogLog(p=4)
    # Empty buffer must raise struct.error on deserialize.
    with pytest.raises(struct.error):
        HyperLogLog.deserialize(b"")
    # Valid p with truncated register payload must raise struct.error.
    with pytest.raises(struct.error):
        HyperLogLog.deserialize(bytes([4]))
    # Invalid p must raise ValueError before reading registers.
    with pytest.raises(ValueError, match=r"should be in range \[4 : 16\]"):
        HyperLogLog.deserialize(bytes([20]))
    # Negative register byte (>= 128) must raise ValueError.
    bad = bytearray(17)
    bad[0] = 4
    bad[4] = 200
    with pytest.raises(ValueError, match=r"\[0, 127\]"):
        HyperLogLog.deserialize(bad)
    # Multidimensional uint8 buffer works via byte cast.
    h.reg[3] = 9
    mat = np.zeros((1, 17), dtype=np.uint8)
    h.serialize(mat)
    assert HyperLogLog.deserialize(mat) == h


def test_update_scalar_matches_batch_and_validates_errors():
    h_scalar = HyperLogLog(p=8, hashfunc=_int_hash32)
    h_batch = HyperLogLog(p=8, hashfunc=_int_hash32)
    values = [0, 1, 2, 0xFFFFFFF5, 123456789, 0, 1, 2, 0x80000001]
    for v in values:
        h_scalar.update(v)
    h_batch.update_batch(values)
    assert h_scalar == h_batch

    h64_scalar = HyperLogLogPlusPlus(p=10, hashfunc=_int_hash64)
    h64_batch = HyperLogLogPlusPlus(p=10, hashfunc=_int_hash64)
    for v in values:
        h64_scalar.update(v)
    h64_batch.update_batch(values)
    assert h64_scalar == h64_batch

    h_neg = HyperLogLog(p=4, hashfunc=lambda _x: -1)
    with pytest.raises(ValueError, match="negative value"):
        h_neg.update(b"x")

    h_over = HyperLogLog(p=4, hashfunc=lambda _x: 1 << 40)
    with pytest.raises(ValueError, match="Hash value overflow"):
        h_over.update(b"x")

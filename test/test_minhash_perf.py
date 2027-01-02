import numpy as np
import pytest

import datasketch.minhash as minhash_mod
from datasketch import MinHash


@pytest.mark.parametrize("scheme", ["affine32", "affine64"])
def test_scalar_update_fast_path_matches_array_fmix_and_numpy_scalars(scheme):
    max_val = (1 << 32) - 1 if scheme == "affine32" else (1 << 64) - 1
    values = [0, 1, 2, 42, 1 << 16, 1 << 31, max_val - 1, max_val]
    if scheme == "affine64":
        values.extend([1 << 32, 1 << 63, (1 << 63) + 12345])

    fast = MinHash(num_perm=128, seed=7, scheme=scheme, hashfunc=lambda x: x)
    ref = MinHash(num_perm=128, seed=7, scheme=scheme, hashfunc=lambda x: x)
    np_scalar = MinHash(num_perm=128, seed=7, scheme=scheme, hashfunc=lambda x: x)
    np_dt = np.uint32 if scheme == "affine32" else np.uint64

    for v in values:
        fast.update(v)
        hv_arr = minhash_mod._fmix(ref._hash_input_array([v]), minhash_mod._SCHEME_WIDTHS[scheme])
        ref.hashvalues = np.minimum(ref.hashvalues, ref.permutations[0] * hv_arr + ref.permutations[1])
        np_scalar.update(np_dt(v))

    np.testing.assert_array_equal(fast.hashvalues, ref.hashvalues)
    np.testing.assert_array_equal(np_scalar.hashvalues, ref.hashvalues)


@pytest.mark.parametrize("scheme", ["affine32", "affine64", "legacy"])
def test_update_batch_matches_scalar_update_across_lazy_and_full_tiles(monkeypatch, scheme):
    max_val = (1 << 32) - 1 if scheme != "affine64" else (1 << 64) - 1
    rng = np.random.RandomState(99)
    tokens = rng.randint(0, max_val, size=25, dtype=np.uint64).tolist()

    m_batch = MinHash(num_perm=64, seed=11, scheme=scheme, hashfunc=lambda x: x)
    m_batch.update(7)
    m_scalar = m_batch.copy()

    # Force small tile size (3 rows) so the buffer is allocated small then grown to block_size.
    monkeypatch.setattr(minhash_mod, "_CPU_BLOCK_BYTES", 3 * m_batch.hashvalues.nbytes)
    m_batch.update_batch(tokens)
    for tok in tokens:
        m_scalar.update(tok)

    assert m_batch.hashvalues.dtype == m_scalar.hashvalues.dtype
    np.testing.assert_array_equal(m_batch.hashvalues, m_scalar.hashvalues)

    # Empty batch leaves sketch unchanged.
    before = m_batch.hashvalues.copy()
    m_batch.update_batch([])
    np.testing.assert_array_equal(m_batch.hashvalues, before)


def test_legacy_mersenne_prime_division_free_modulo_boundaries():
    p = (1 << 61) - 1
    max_u64 = (1 << 64) - 1
    # Choose (a, b) pairs whose products + offsets hit critical Mersenne fold boundaries.
    # For each boundary target value, pick an input hv in [0, 2**64 - 1] that produces exact wraparound cases.
    edge_hvs = [
        0,
        1,
        2,
        (1 << 31) - 1,
        1 << 31,
        (1 << 32) - 2,
        (1 << 32) - 1,
        p - 1,
        p,
        p + 1,
        (1 << 63) - 1,
        1 << 63,
        max_u64 - 1,
        max_u64,
    ]
    m_batch = MinHash(num_perm=64, seed=13, scheme="legacy", hashfunc=lambda x: x)
    m_scalar = m_batch.copy()

    m_batch.update_batch(edge_hvs)
    a, b = m_scalar.permutations
    u64_mask = (1 << 64) - 1
    for hv in edge_hvs:
        # Reference using exact uint64 wraparound followed by arbitrary-precision mod (2**61 - 1).
        phv = np.array(
            [((int(ai) * hv + int(bi)) & u64_mask) % p & 0xFFFFFFFF for ai, bi in zip(a, b)],
            dtype=np.uint64,
        )
        m_scalar.hashvalues = np.minimum(m_scalar.hashvalues, phv)

    np.testing.assert_array_equal(m_batch.hashvalues, m_scalar.hashvalues)

    # Also test extreme custom (a, b) permutations engineered so (a * hv + b) mod 2**64
    # hits exact multiples of p and max_u64.
    m_custom = MinHash(num_perm=8, seed=1, scheme="legacy", hashfunc=lambda x: x)
    a_custom = np.array([1, 1, 1, (1 << 32) - 1, (1 << 32) - 1, 1 << 31, 3, 5], dtype=np.uint64)
    b_custom = np.array(
        [0, p - 1, p, 0, (1 << 61) - 1, (1 << 63) - 1, (1 << 64) - 1 - 5 * ((1 << 32) - 1), p - 7],
        dtype=np.uint64,
    )
    m_custom.permutations = np.array([a_custom, b_custom])
    m_ref_custom = m_custom.copy()

    for hv in edge_hvs:
        m_custom.update(hv)
        expected = np.array(
            [((int(ai) * hv + int(bi)) & u64_mask) % p & 0xFFFFFFFF for ai, bi in zip(a_custom, b_custom)],
            dtype=np.uint64,
        )
        m_ref_custom.hashvalues = np.minimum(m_ref_custom.hashvalues, expected)
    np.testing.assert_array_equal(m_custom.hashvalues, m_ref_custom.hashvalues)

    m_custom.update_batch(edge_hvs)
    np.testing.assert_array_equal(m_custom.hashvalues, m_ref_custom.hashvalues)


def test_update_batch_late_failure_preserves_state_legacy_and_affine(monkeypatch):
    for scheme in ("legacy", "affine32", "affine64"):
        m = MinHash(num_perm=16, seed=5, scheme=scheme, hashfunc=int)
        m.update(10)
        before = m.hashvalues.copy()
        monkeypatch.setattr(minhash_mod, "_CPU_BLOCK_BYTES", 1)

        def failing_stream():
            yield 1
            yield 2
            raise RuntimeError("stream aborted")

        with pytest.raises(RuntimeError, match="stream aborted"):
            m.update_batch(failing_stream())
        np.testing.assert_array_equal(m.hashvalues, before)

        if scheme == "legacy":
            with pytest.raises(OverflowError):
                m.update_batch([1, -1])
            np.testing.assert_array_equal(m.hashvalues, before)
            with pytest.raises(OverflowError):
                m.update_batch([1, 1 << 64])
            np.testing.assert_array_equal(m.hashvalues, before)

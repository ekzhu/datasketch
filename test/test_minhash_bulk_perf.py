from __future__ import annotations

import numpy as np
import pytest

from datasketch import MinHash


def _reference_bulk(docs, **kwargs):
    out = []
    for doc in docs:
        m = MinHash(**kwargs)
        m.update_batch(doc)
        out.append(m)
    return out


@pytest.mark.parametrize("scheme", ["affine32", "affine64", "legacy"])
@pytest.mark.parametrize(
    "docs",
    [
        [],
        [[]],
        [[], [], []],
        [[b"a"]],
        [[b"a"], [b"b"], [b"c"], [b"d"]],
        [[b"a", b"b"], [b"c", b"d"], [b"e", b"f"]],
        [[], [b"a"], [b"a", b"b", b"c"], [], [b"x", b"y"], [b"z"]],
        [[f"d{i}_t{j}".encode() for j in range(i % 9)] for i in range(40)],
    ],
    ids=[
        "empty-corpus",
        "single-empty",
        "all-empty",
        "single-one",
        "uniform-1",
        "uniform-2",
        "mixed-with-empty",
        "variable-40",
    ],
)
def test_bulk_and_generator_match_reference(scheme, docs):
    kwargs = {"num_perm": 32, "seed": 7, "scheme": scheme}
    expected = _reference_bulk(docs, **kwargs)
    got_bulk = MinHash.bulk(docs, **kwargs)
    got_gen = list(MinHash.generator(docs, **kwargs))
    assert got_bulk == expected
    assert got_gen == expected


@pytest.mark.parametrize("scheme", ["affine32", "affine64", "legacy"])
def test_bulk_and_generator_multitile_boundaries(monkeypatch, scheme):
    kwargs = {"num_perm": 16, "seed": 3, "scheme": scheme}
    # Force 4-row tile size to exercise multi-tile batching and oversized documents.
    monkeypatch.setattr(MinHash, "_BULK_TILE_BYTES", 4 * 16 * (8 if scheme != "affine32" else 4))
    docs = [
        [],
        [b"t0"],
        [f"a{i}".encode() for i in range(4)],
        [f"b{i}".encode() for i in range(4)],
        [f"c{i}".encode() for i in range(2)],
        [f"big{i}".encode() for i in range(13)],
        [b"tail1"],
        [b"tail2", b"tail3"],
    ]
    expected = _reference_bulk(docs, **kwargs)
    assert MinHash.bulk(docs, **kwargs) == expected
    assert list(MinHash.generator(docs, **kwargs)) == expected


@pytest.mark.parametrize("scheme", ["affine32", "affine64", "legacy"])
def test_bulk_preserves_preseeded_hashvalues(monkeypatch, scheme):
    dtype = np.uint32 if scheme == "affine32" else np.uint64
    seed_hv = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=dtype)
    kwargs = {"hashvalues": seed_hv, "seed": 11, "scheme": scheme}
    monkeypatch.setattr(MinHash, "_BULK_TILE_BYTES", 4 * seed_hv.nbytes)
    docs = [
        [b"x", b"y"],
        [b"x", b"y", b"z", b"w", b"q"],
        [b"alpha", b"beta", b"gamma"],
        [],
    ]
    expected = _reference_bulk(docs, **kwargs)
    got_bulk = MinHash.bulk(docs, **kwargs)
    got_gen = list(MinHash.generator(docs, **kwargs))
    assert got_bulk == expected
    assert got_gen == expected


def test_bulk_accepts_generator_inputs_and_preserves_independence():
    docs = ((f"tok{i}_{j}".encode() for j in range(5)) for i in range(6))
    res = MinHash.bulk(docs, num_perm=32, seed=5)
    assert len(res) == 6
    expected = _reference_bulk([[f"tok{i}_{j}".encode() for j in range(5)] for i in range(6)], num_perm=32, seed=5)
    assert res == expected
    # Mutating one sketch must not affect neighbors or future bulk calls.
    orig_1 = res[1].hashvalues.copy()
    res[0].hashvalues[:] = 0
    np.testing.assert_array_equal(res[1].hashvalues, orig_1)


def test_generator_is_lazy():
    consumed = 0

    def stream():
        nonlocal consumed
        for i in range(10):
            consumed += 1
            yield [f"doc{i}_a".encode(), f"doc{i}_b".encode()]

    gen = MinHash.generator(stream(), num_perm=16)
    first = next(gen)
    assert consumed == 1
    assert len(first) == 16
    rest = list(gen)
    assert consumed == 10
    assert len(rest) == 9


def test_bulk_preserves_gpu_mode_and_custom_hashfunc_errors():
    res = MinHash.bulk([[b"a", b"b"]], num_perm=16, gpu_mode="detect")
    assert res[0]._gpu_mode == "detect"
    assert res[0]._a_gpu is None
    assert res[0]._b_gpu is None

    bad_hash = lambda _x: -1
    with pytest.raises(ValueError, match="out of range"):
        MinHash.bulk([[b"a"]], num_perm=8, hashfunc=bad_hash)
    with pytest.raises(ValueError, match="out of range"):
        list(MinHash.generator([[b"a"]], num_perm=8, hashfunc=bad_hash))


def test_bulk_and_generator_subclass_fallback():
    copy_calls = 0

    class CustomMinHash(MinHash):
        def copy(self):
            nonlocal copy_calls
            copy_calls += 1
            return super().copy()

    docs = [[b"a", b"b"], [b"c", b"d"]]
    bulk_res = CustomMinHash.bulk(docs, num_perm=16)
    assert copy_calls == 2
    gen_res = list(CustomMinHash.generator(docs, num_perm=16))
    assert copy_calls == 4
    assert bulk_res == gen_res

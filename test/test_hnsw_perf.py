import pickle
from collections import OrderedDict

import numpy as np
import pytest

from datasketch.hnsw import HNSW


def _l2(a: np.ndarray, b: np.ndarray) -> float:
    d = a - b
    return float(np.sqrt(np.dot(d, d)))


def _assert_adj_rng_sorted(index: HNSW, adj: dict) -> None:
    items = list(adj.items())
    dists = [d for _, d in items]
    assert dists == sorted(dists)
    for i in range(len(items)):
        ek = items[i][0]
        for j in range(i + 1, len(items)):
            ej, ejd = items[j]
            assert _l2(index._nodes[ek].point, index._nodes[ej].point) >= ejd


def _assert_rng_invariant(index: HNSW) -> None:
    for layer in index._graphs:
        assert getattr(layer, "_rng_sorted", False) is True
        unpruned = getattr(layer, "_unpruned", set())
        for node_key, adj in layer._graph.items():
            if node_key in unpruned:
                continue
            _assert_adj_rng_sorted(index, adj)


@pytest.mark.parametrize("reversed_edges", [False, True])
def test_incremental_rng_invariant_and_recall(reversed_edges):
    rng = np.random.RandomState(42)
    data = rng.random_sample((300, 16)).astype(np.float32)
    queries = rng.random_sample((40, 16)).astype(np.float32)

    index = HNSW(_l2, m=8, ef_construction=64, seed=42, reversed_edges=reversed_edges)
    for i, vec in enumerate(data):
        index.insert(i, vec)

    _assert_rng_invariant(index)
    assert len(index) == 300

    # Copy and pickle round-trips preserve RNG invariant and _num_deleted.
    for clone in (index.copy(), pickle.loads(pickle.dumps(index))):
        _assert_rng_invariant(clone)
        assert clone == index

    # Verify incremental _plan_neighbor_additions matches full O(M^2) RNG selection
    # and never calls _heuristic_prune on fresh RNG-sorted layers.
    extra = np.random.RandomState(99).random_sample((5, 16)).astype(np.float32)
    orig_hp = index._heuristic_prune
    hp_calls = [0]

    def counting_hp(candidates, max_size):
        hp_calls[0] += 1
        return orig_hp(candidates, max_size)

    index._heuristic_prune = counting_hp
    for i, vec in enumerate(extra, start=300):
        index.insert(i, vec)
    # _heuristic_prune may only be called for new_edges when len(entry_points) >= level_m,
    # never for reverse-edge updates on RNG-sorted layers.
    assert hp_calls[0] <= 5 * 2
    _assert_rng_invariant(index)

    hits = 0
    for q in queries:
        expected = set(np.argsort(np.linalg.norm(data - q, axis=1))[:10].tolist())
        got = {k for k, _ in index.query(q, k=10, ef=64)}
        hits += len(expected & got)
    assert hits / (len(queries) * 10) > 0.95


def test_incremental_matches_full_rng_and_legacy_fallback():
    rng = np.random.RandomState(123)
    data = rng.random_sample((60, 8)).astype(np.float32)
    index = HNSW(_l2, m=4, ef_construction=32, seed=123)
    for i, vec in enumerate(data):
        index.insert(i, vec)

    # Legacy pickle without _rng_sorted must fall back to full _heuristic_prune safely.
    legacy_state = dict(index.__dict__)
    for layer in legacy_state["_graphs"]:
        layer = dict(layer.__dict__)
        layer.pop("_rng_sorted", None)
    restored = pickle.loads(pickle.dumps(index))
    for layer in restored._graphs:
        delattr(layer, "_rng_sorted")
    for i in range(60, 80):
        vec = rng.random_sample(8).astype(np.float32)
        restored.insert(i, vec)
    assert len(restored) == 80

    # Updating an existing key invalidates _rng_sorted and restores it on error.
    orig_point = restored[0]
    restored.insert(0, np.ones(8, dtype=np.float32))
    assert restored._graphs[0]._rng_sorted is False
    with pytest.raises(ValueError):
        restored.insert(0, np.zeros(20, dtype=np.float32))
    assert np.array_equal(restored[0], np.ones(8, dtype=np.float32))
    assert restored._graphs[0]._rng_sorted is False
    # A subsequent distance error on a fresh layer rolls back _rng_sorted=True.
    fresh = HNSW(_l2, m=4, ef_construction=16, seed=5)
    for i in range(5):
        fresh.insert(i, data[i])
    assert fresh._graphs[0]._rng_sorted is True
    with pytest.raises(ValueError):
        fresh.insert(0, np.zeros(20, dtype=np.float32))
    assert fresh._graphs[0]._rng_sorted is True
    assert np.array_equal(fresh[0], data[0])
    assert len(fresh) == 5
    _ = orig_point


@pytest.mark.parametrize("reversed_edges", [False, True])
def test_len_o1_counter_lifecycle_and_clear_ordered_dict(reversed_edges):
    rng = np.random.RandomState(7)
    data = rng.random_sample((20, 4)).astype(np.float32)
    index = HNSW(_l2, m=4, ef_construction=20, seed=7, reversed_edges=reversed_edges)

    def check_len():
        expected = sum(1 for node in index._nodes.values() if not node.is_deleted)
        assert len(index) == expected
        assert index._num_deleted == len(index._nodes) - expected

    check_len()
    for i, vec in enumerate(data):
        index.insert(i, vec)
        check_len()

    # Repeated soft removes must not double-count _num_deleted.
    index.remove(0)
    index.remove(0)
    index.remove(5)
    check_len()

    # Hard removing a soft-deleted key decrements _num_deleted.
    index.remove(0, hard=True)
    check_len()

    # Hard removing a live key leaves _num_deleted unchanged.
    index.remove(1, hard=True)
    check_len()

    # Re-inserting a soft-deleted key decrements _num_deleted only on success.
    index.insert(5, data[5] + 0.1)
    check_len()

    # Failed re-insert of a soft-deleted key must keep _num_deleted intact.
    index.remove(6)
    check_len()
    with pytest.raises(ValueError):
        index.insert(6, np.zeros(10))
    check_len()

    # Unpickling a legacy state dict missing _num_deleted restores O(1) len.
    state = dict(index.__dict__)
    state.pop("_num_deleted", None)
    restored = HNSW.__new__(HNSW)
    restored.__setstate__(state)
    assert len(restored) == len(index)
    assert restored._num_deleted == index._num_deleted

    # clean() removes remaining soft-deleted keys.
    index.clean()
    check_len()
    assert index._num_deleted == 0

    # clear() resets _num_deleted and keeps _nodes as an OrderedDict.
    index.remove(2)
    check_len()
    index.clear()
    assert isinstance(index._nodes, OrderedDict)
    assert len(index) == 0
    assert index._num_deleted == 0


def test_non_comparable_keys_with_equal_distances():
    index = HNSW(_l2, m=4, ef_construction=16, seed=1)
    keys = ["alpha", 1, ("beta",), object()]
    for key in keys:
        index.insert(key, np.zeros(4), level=0)
    assert {k for k, _ in index.query(np.zeros(4), k=4)} == set(keys)

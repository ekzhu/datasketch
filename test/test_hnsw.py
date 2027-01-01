import gc
import unittest
import warnings
import weakref

import numpy as np
import pytest

from datasketch.hnsw import HNSW, _LayerWithReversedEdges
from datasketch.minhash import MinHash


def l2_distance(x, y):
    return np.linalg.norm(x - y)


def test_reversed_skips_deleted_keys():
    index = HNSW(l2_distance, seed=1)
    assert list(reversed(index)) == []
    for i, key in enumerate(("a", "b", "c", "d")):
        index.insert(key, np.array([i]), level=0)
    index.remove("b")
    index.remove("d", hard=True)
    assert list(reversed(index)) == list(index.reversed()) == ["c", "a"]


def jaccard_distance(x, y):
    return 1.0 - float(len(np.intersect1d(x, y, assume_unique=False))) / float(len(np.union1d(x, y)))


@pytest.mark.parametrize("cleared", [False, True])
@pytest.mark.parametrize("hard", [False, True])
def test_key_added_back_after_remove_is_newest(hard, cleared):
    index = HNSW(lambda a, b: float(np.linalg.norm(a - b)), seed=1)
    if cleared:
        index.insert("z", np.zeros(2))
        index.clear()
    for i, key in enumerate("abc"):
        index.insert(key, np.full(2, float(i)))

    index.insert("b", np.ones(2))
    assert list(index) == ["a", "b", "c"]

    index.remove("a", hard=hard)
    index.insert("a", np.full(2, 3.0))

    assert list(index) == ["b", "c", "a"]
    assert index.copy().popitem()[0] == "a"
    assert index.popitem(last=False)[0] == "b"


def test_failed_insert_of_removed_key_keeps_order():
    index = HNSW(lambda a, b: float(np.linalg.norm(a - b)), seed=1)
    for i, key in enumerate("abc"):
        index.insert(key, np.full(2, float(i)))
    index.remove("a")

    with pytest.raises(ValueError):
        index.insert("a", np.zeros(3))

    assert list(index._nodes) == ["a", "b", "c"]


@pytest.mark.parametrize("k", [50, 100])
def test_query_returns_k_neighbors_above_ef_construction(k):
    points = np.random.RandomState(0).rand(100, 2)
    index = HNSW(l2_distance, ef_construction=10, seed=0)
    for i, point in enumerate(points):
        index.insert(i, point)
    query = np.zeros(2)
    expected = np.argsort(np.linalg.norm(points - query, axis=1))[:k].tolist()
    assert [key for key, _ in index.query(query, k=k)] == expected


@pytest.mark.parametrize("reversed_edges", [False, True])
def test_moved_points_stay_reachable(reversed_edges):
    random = np.random.RandomState(0)
    index = HNSW(l2_distance, m=6, ef_construction=40, seed=0, reversed_edges=reversed_edges)
    index.update(dict(enumerate(random.rand(200, 4))))
    points = random.rand(200, 4)
    index.update(dict(enumerate(points)))

    found = 0
    for query in random.rand(50, 4):
        expected = np.argsort(np.linalg.norm(points - query, axis=1))[:10].tolist()
        found += len(set(expected) & {key for key, _ in index.query(query, k=10)})
    assert found / 500 > 0.95


@pytest.mark.parametrize("reversed_edges", [False, True])
def test_update_refreshes_incoming_edge_distances(reversed_edges):
    index = HNSW(l2_distance, m=2, ef_construction=5, seed=0, reversed_edges=reversed_edges)
    index.update(dict(enumerate(np.random.RandomState(0).rand(5, 2))))

    index.insert(1, np.array([3.0, 3.0]))

    # Node 2 points to node 1, but is neither an old nor a new neighbor of it.
    assert 1 in index._graphs[0][2]
    assert 2 not in index._graphs[0][1]
    for layer in index._graphs:
        for key in layer:
            for neighbor, distance in layer[key].items():
                assert distance == pytest.approx(l2_distance(index[key], index[neighbor]))


@pytest.mark.parametrize("reversed_edges", [False, True])
@pytest.mark.parametrize("key", [1, 3])
def test_update_failing_at_any_distance_call_leaves_index_unchanged(key, reversed_edges):
    calls_left = [None]

    def flaky_distance(x, y):
        if calls_left[0] is not None:
            if calls_left[0] == 0:
                raise RuntimeError("distance failure mid-update")
            calls_left[0] -= 1
        return l2_distance(x, y)

    index = HNSW(flaky_distance, m=2, ef_construction=5, seed=0, reversed_edges=reversed_edges)
    index.update(dict(enumerate(np.random.RandomState(0).rand(12, 2))))
    before = index.copy()

    failures = 0
    while True:
        calls_left[0] = failures
        try:
            index.insert(key, np.array([2.0, 2.0]))
        except RuntimeError:
            calls_left[0] = None
            assert index == before
            failures += 1
        else:
            break
    assert failures > 0
    assert index != before


@pytest.mark.parametrize("reversed_edges", [False, True])
@pytest.mark.parametrize("key, soft_deleted", [(0, False), (1, False), (1, True)])
def test_failed_hard_remove_preserves_index(key, soft_deleted, reversed_edges):
    fail_at = None
    calls = 0

    def flaky_distance(x, y):
        nonlocal calls
        if calls == fail_at:
            raise RuntimeError("distance failure during removal")
        calls += 1
        return l2_distance(x, y)

    index = HNSW(flaky_distance, m=2, ef_construction=5, seed=0, reversed_edges=reversed_edges)
    for i, level in enumerate([2, 1, 0, 0]):
        index.insert(i, np.array([float(i)]), level=level)
    if soft_deleted:
        index.remove(key)
    before = index.copy()
    expected = before.copy()
    calls = 0
    expected.remove(key, hard=True)
    assert calls > 0

    # Fail at each distance call, including after some neighbors have already been repaired.
    for step in range(calls):
        fail_at = step
        calls = 0
        with pytest.raises(RuntimeError, match="distance failure during removal"):
            index.remove(key, hard=True)
        assert index == before

    fail_at = None
    index.remove(key, hard=True)
    assert index == expected


@pytest.mark.parametrize("reversed_edges", [False, True])
@pytest.mark.parametrize("initial_state", ["empty", "populated", "cleared"])
def test_copy_preserves_reversed_edges_when_inserting(reversed_edges, initial_state):
    original = HNSW(l2_distance, reversed_edges=reversed_edges, seed=42)
    if initial_state != "empty":
        original.insert(0, np.array([0.0, 0.0]), level=0)
    if initial_state == "cleared":
        original.clear()
    copied = original.copy()
    assert original == copied

    for index in (original, copied):
        index.insert(1, np.array([1.0, 0.0]), level=1)
        index.insert(2, np.array([2.0, 0.0]), level=2)
    assert original == copied
    assert original.query(np.array([1.0, 0.0]), k=2) == copied.query(np.array([1.0, 0.0]), k=2)

    for index in (original, copied):
        index.remove(1, hard=True)
    assert original == copied
    assert 1 not in copied

    for index in (original, copied):
        index.clear()
        index.insert(3, np.array([3.0, 0.0]), level=0)
    assert original == copied


@pytest.mark.parametrize("reversed_edges", [False, True])
def test_merge_preserves_reversed_edges(reversed_edges):
    original = HNSW(l2_distance, seed=42, reversed_edges=reversed_edges)
    other = HNSW(l2_distance, seed=42, reversed_edges=not reversed_edges)
    assert original != other
    other.insert(1, np.array([1.0]))
    merged = original.merge(other)
    original.insert(1, np.array([1.0]))
    assert merged == original


@pytest.mark.parametrize("reversed_edges", [False, True])
def test_query_across_deleted_neighbor_before_and_after_clean(reversed_edges):
    index = HNSW(l2_distance, m=2, m0=2, reversed_edges=reversed_edges)
    # At level zero these collinear points form the chain 0 -- 1 -- 2.
    for key in range(3):
        index.insert(key, np.array([float(key)]), level=0)

    index.remove(1)
    expected = [(0, 0.0), (2, 2.0)]
    assert index.query(index[0], k=2, ef=2) == expected

    index.clean()
    assert index.query(index[0], k=2, ef=2) == expected


@pytest.mark.parametrize("hard", [False, True])
def test_reversed_edges_release_removed_key(hard):
    class Key:
        pass

    index = HNSW(l2_distance, reversed_edges=True)
    index.insert("anchor", np.array([0.0]), level=1)
    key = Key()
    ref = weakref.ref(key)
    index.insert(key, np.array([1.0]), level=1)

    index.remove(key, hard=hard)
    if not hard:
        index.clean()
    del key
    gc.collect()

    assert ref() is None
    assert index.query(np.array([0.0]), k=1) == [("anchor", 0.0)]


@pytest.fixture(params=["mixed", "opaque", "integer"])
def hashable_keys(request):
    if request.param == "mixed":
        return ["first", 1, ("third",)]
    if request.param == "opaque":
        return [object(), object(), object()]
    return [0, 1, 2]


@pytest.mark.parametrize("reversed_edges", [False, True])
def test_hnsw_hashable_keys_with_duplicate_points(hashable_keys, reversed_edges):
    index = HNSW(l2_distance, m=4, seed=12, reversed_edges=reversed_edges)
    point = np.zeros(2)
    for key in hashable_keys:
        index.insert(key, point, level=1)
    assert {key for key, _ in index.query(point, k=3)} == set(hashable_keys)
    assert all(distance == 0 for _, distance in index.query(point, k=None))
    index.insert(hashable_keys[1], point)
    index.remove(hashable_keys[0], hard=True)
    assert {key for key, _ in index.query(point, k=None)} == set(hashable_keys[1:])
    index.remove(hashable_keys[1])
    assert index.query(point, k=1) == [(hashable_keys[2], 0)]


@pytest.mark.parametrize("reversed_edges", [False, True])
def test_hnsw_hashable_keys_with_equal_query_distances(hashable_keys, reversed_edges):
    index = HNSW(l2_distance, m=4, seed=12, reversed_edges=reversed_edges)
    for key, coordinate in zip(hashable_keys, [-2.0, 2.0, 5.0]):
        index.insert(key, np.array([coordinate]), level=0)
    for k in [2, None]:
        results = index.query(np.zeros(1), k=k)
        expected_keys = hashable_keys[:2] if k == 2 else hashable_keys
        assert {key for key, _ in results} == set(expected_keys)
        for key, distance in results:
            assert distance == float(np.linalg.norm(index[key]))


@pytest.mark.parametrize("reversed_edges", [False, True])
def test_hnsw_hashable_keys_with_soft_deleted_ties(hashable_keys, reversed_edges):
    index = HNSW(l2_distance, m=4, seed=12, reversed_edges=reversed_edges)
    for key, coordinate in zip(hashable_keys, [-2.0, 2.0, 5.0]):
        index.insert(key, np.array([coordinate]), level=1)
    index.remove(hashable_keys[0])
    index.remove(hashable_keys[1])
    assert index.query(np.zeros(1), k=1) == [(hashable_keys[2], 5.0)]


@pytest.mark.parametrize("reversed_edges", [False, True])
def test_hnsw_pruning_hashable_keys_at_equal_distance(hashable_keys, reversed_edges):
    index = HNSW(l2_distance, m=4, seed=12, reversed_edges=reversed_edges)
    for key, coordinate in zip(hashable_keys, [-2.0, 2.0, 5.0]):
        index.insert(key, np.array([coordinate]), level=0)
    candidates = [(2.0, key) for key in hashable_keys[:2]]
    selected = index._heuristic_prune(candidates, max_size=2)
    assert {key for _, key in selected} == set(hashable_keys[:2])
    assert [distance for distance, _ in selected] == [2.0, 2.0]


def test_insert_rejects_none_key():
    index = HNSW(l2_distance, seed=1)
    for insert in (
        lambda: index.insert(None, np.zeros(2), level=0),
        lambda: index.__setitem__(None, np.zeros(2)),
        lambda: index.update({None: np.zeros(2)}),
        lambda: index.setdefault(None, np.zeros(2)),
    ):
        with pytest.raises(ValueError, match="None"):
            insert()
    assert len(index) == 0
    assert list(index) == []
    index.insert(0, np.zeros(2), level=0)
    assert index.query(np.zeros(2), k=1)[0][0] == 0


@pytest.mark.parametrize("reversed_edges", [False, True])
def test_insert_rejects_negative_level(reversed_edges):
    index = HNSW(l2_distance, seed=1, reversed_edges=reversed_edges)
    index.insert("a", np.ones(2), level=0)
    with pytest.raises(ValueError, match="negative"):
        index.insert("b", np.zeros(2), level=-1)
    assert list(index) == ["a"]
    assert "b" not in index

    index.insert("b", np.zeros(2), level=0)
    index.insert("c", np.full(2, 2.0))
    assert {key for key, _ in index.query(np.zeros(2), k=3)} == {"a", "b", "c"}


@pytest.mark.parametrize("m", [1, 0, -1, -16, False, True, 1.5, float("nan"), float("inf")])
def test_init_rejects_invalid_m(m):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="m"):
            HNSW(l2_distance, m=m)
    assert caught == []


@pytest.mark.parametrize("m0", [0, -1, -8, False, True, 0.5, float("nan"), float("inf")])
def test_init_rejects_invalid_m0(m0):
    with pytest.raises(ValueError, match="m0"):
        HNSW(l2_distance, m0=m0)


@pytest.mark.parametrize("m0", [None, 1, np.int64(2)])
def test_init_accepts_minimum_valid_neighbor_limits(m0):
    index = HNSW(l2_distance, m=2, m0=m0, seed=7)
    assert type(index._m) is int
    assert type(index._m0) is int
    assert index._m0 == (4 if m0 is None else int(m0))
    index.insert("a", np.zeros(2))
    index.insert("b", np.ones(2))
    assert list(index) == ["a", "b"]
    results = index.query(np.ones(2), k=2)
    assert results[0][0] == "b"
    assert {key for key, _ in results} == {"a", "b"}


@pytest.mark.parametrize("reversed_edges", [False, True])
def test_init_converts_narrow_numpy_int_m_without_overflow(reversed_edges):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        index = HNSW(l2_distance, m=np.uint8(128), seed=7, reversed_edges=reversed_edges)
    assert caught == []
    assert type(index._m) is int
    assert type(index._m0) is int
    assert index._m == 128
    assert index._m0 == 256
    index.insert("a", np.zeros(2))
    index.insert("b", np.ones(2))
    results = index.query(np.ones(2), k=2)
    assert results[0][0] == "b"
    assert {key for key, _ in results} == {"a", "b"}


def test_layer_with_reversed_edges_initializes_initial_key():
    layer = _LayerWithReversedEdges("a")
    assert "a" in layer
    assert layer.get_reverse_edges("a") == set()
    assert layer.get_reverse_edges("missing") == set()
    assert layer.copy() == layer

    layer["b"] = {"a": 1.0}
    assert layer.get_reverse_edges("a") == {"b"}
    assert layer.get_reverse_edges("b") == set()
    del layer["a"]
    assert layer.get_reverse_edges("a") == {"b"}
    del layer["b"]
    assert layer.get_reverse_edges("a") == set()


@pytest.mark.parametrize("ef_construction", [0, -1, -10, False, True, 1.5, float("nan"), float("inf"), "10"])
def test_init_rejects_invalid_ef_construction(ef_construction):
    with pytest.raises(ValueError, match="ef_construction"):
        HNSW(l2_distance, ef_construction=ef_construction)


def test_init_converts_narrow_numpy_int_ef_construction_without_overflow():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        index = HNSW(l2_distance, ef_construction=np.uint8(255), seed=7)
    assert caught == []
    assert type(index._ef_construction) is int
    assert index._ef_construction == 255
    for i in range(5):
        index.insert(i, np.array([float(i)]))
    # Hard removal calls _repair_connections(..., ef + 1); uint8(255) + 1 would overflow to 0.
    index.remove(2, hard=True)
    assert 2 not in index
    assert len(index.query(np.array([2.0]), k=4)) == 4


@pytest.mark.parametrize("level", [False, True, 0.5, 1.5, float("nan"), float("inf"), "1"])
def test_insert_rejects_non_integer_level(level):
    index = HNSW(l2_distance, seed=1)
    index.insert("a", np.zeros(2), level=0)
    with pytest.raises(ValueError, match="level"):
        index.insert("b", np.ones(2), level=level)
    assert list(index) == ["a"]


@pytest.mark.parametrize("ef", [0, -1, False, True, 1.5, float("nan"), float("inf"), "10"])
def test_ef_validation_across_insert_query_remove_clean(ef):
    index = HNSW(l2_distance, seed=1)
    index.insert("a", np.array([0.0]), level=0)
    index.insert("b", np.array([1.0]), level=0)
    with pytest.raises(ValueError, match="ef"):
        index.insert("c", np.array([2.0]), ef=ef)
    assert "c" not in index
    with pytest.raises(ValueError, match="ef"):
        index.insert("a", np.array([0.5]), ef=ef)
    assert np.array_equal(index["a"], np.array([0.0]))
    with pytest.raises(ValueError, match="ef"):
        index.query(np.array([0.0]), k=1, ef=ef)
    with pytest.raises(ValueError, match="ef"):
        index.remove("b", hard=True, ef=ef)
    assert "b" in index
    index.remove("b", hard=False)
    with pytest.raises(ValueError, match="ef"):
        index.clean(ef=ef)


@pytest.mark.parametrize("k", [-1, -5, False, True, 0.5, 1.5, float("nan"), float("inf"), "2"])
def test_query_rejects_invalid_k(k):
    index = HNSW(l2_distance, seed=1)
    index.insert("a", np.array([0.0]), level=0)
    with pytest.raises(ValueError, match="k"):
        index.query(np.array([0.0]), k=k)


def test_query_k_zero_returns_empty_list():
    index = HNSW(l2_distance, seed=1)
    with pytest.raises(ValueError, match="Entry point"):
        index.query(np.array([0.0]), k=0)
    index.insert("a", np.array([0.0]), level=0)
    index.insert("b", np.array([1.0]), level=0)
    assert index.query(np.array([0.0]), k=0) == []
    assert index.query(np.array([0.0]), k=np.int64(1)) == [("a", 0.0)]


class TestHNSW(unittest.TestCase):
    def test_pop_explicit_defaults_for_absent_points(self):
        points = self._create_random_points(n=3)
        index = self._create_index(points)
        index.remove(1)
        keys = list(index)
        results = index.query(points[0], k=2)
        for hard in [False, True]:
            for key in [99, 1]:
                for default in [None, points[0], object()]:
                    self.assertIs(index.pop(key, default, hard=hard), default)
                    self.assertEqual(list(index), keys)
                    self.assertEqual(index.query(points[0], k=2), results)
        self.assertTrue(index._nodes[1].is_deleted)

    def test_pop_without_default_raises_for_absent_points(self):
        points = self._create_random_points(n=3)
        index = self._create_index(points)
        index.remove(1)
        for hard in [False, True]:
            for key in [99, 1]:
                with self.assertRaises(KeyError) as error:
                    index.pop(key, hard=hard)
                self.assertEqual(error.exception.args, (key,))
        self.assertEqual(len(index), 2)

    def test_pop_existing_point_with_none_default(self):
        points = self._create_random_points(n=3)
        for hard in [False, True]:
            index = self._create_index(points)
            stored = index[0]
            self.assertIs(index.pop(0, None, hard=hard), stored)
            self.assertNotIn(0, index)
            self.assertEqual(len(index), 2)
            self.assertEqual(len(index.query(points[1], k=2)), 2)

    def test_setdefault_returns_the_stored_point(self):
        point, other = self._create_random_points(n=2)
        index = self._create_index([point])

        self.assertIs(index.setdefault(0, other), index[0])
        self.assertTrue(np.array_equal(index[0], point))
        self.assertIs(index.setdefault(1, other), index[1])
        self.assertTrue(np.array_equal(index[1], other))

        index.remove(1)
        self.assertIs(index.setdefault(1, point), index[1])
        self.assertTrue(np.array_equal(index[1], point))

    def _create_random_points(self, n=100, dim=10):
        return np.random.rand(n, dim)

    def _create_index(self, vecs, keys=None):
        hnsw = HNSW(
            distance_func=l2_distance,
            m=16,
            ef_construction=100,
        )
        self._insert_points(hnsw, vecs, keys)
        return hnsw

    def _search_index(self, index, queries, k=10):
        return self._search_index_dist(index, queries, l2_distance, k)

    def _insert_points(self, index, points, keys=None):
        original_length = len(index)

        if keys is None:
            keys = list(range(len(points)))

        for i, (key, point) in enumerate(zip(keys, points)):
            # Test insert.
            if i % 2 == 0:
                index.insert(key, point)
            else:
                index[key] = point
            # Make sure the entry point is set.
            self.assertTrue(index._entry_point is not None)
            # Test contains.
            self.assertIn(key, index)
            if original_length == 0:
                self.assertNotIn(key + 1, index)
            # Test get.
            self.assertTrue(np.array_equal(index.get(key), point))
            self.assertTrue(np.array_equal(index[key], point))

        if original_length == 0:
            # Test length.
            self.assertEqual(len(index), len(points))

            # Test order.
            for key_indexed, key in zip(index, keys):
                self.assertEqual(key_indexed, key)
            for key_indexed, key in zip(index.keys(), keys):
                self.assertEqual(key_indexed, key)
            for vec_indexed, vec in zip(index.values(), points):
                self.assertTrue(np.array_equal(vec_indexed, vec))
            for (key_indexed, vec_indexed), key, vec in zip(index.items(), keys, points):
                self.assertEqual(key_indexed, key)
                self.assertTrue(np.array_equal(vec_indexed, vec))

    def _search_index_dist(self, index, queries, distance_func, k=10):
        for i in range(len(queries)):
            results = index.query(queries[i], 10)
            # Check graph connectivity.
            self.assertEqual(len(results), 10)
            for j in range(len(results) - 1):
                self.assertLessEqual(
                    distance_func(index[results[j][0]], queries[i]),
                    distance_func(index[results[j + 1][0]], queries[i]),
                )

    def test_search(self):
        data = self._create_random_points()
        hnsw = self._create_index(data)
        self._search_index(hnsw, data)

    def test_upsert(self):
        data = self._create_random_points()
        hnsw = self._create_index(data)
        new_data = self._create_random_points(n=10, dim=10)
        self._insert_points(hnsw, new_data)
        self._search_index(hnsw, new_data)

    def test_update(self):
        data = self._create_random_points()
        hnsw = self._create_index(data)
        new_data = self._create_random_points(n=10, dim=10)
        hnsw.update({i: new_data[i] for i in range(len(new_data))})
        self._search_index(hnsw, new_data)

    def test_merge(self):
        data1 = self._create_random_points()
        data2 = self._create_random_points()
        hnsw1 = self._create_index(data1, keys=list(range(len(data1))))
        hnsw2 = self._create_index(data2, keys=list(range(len(data1), len(data1) + len(data2))))
        new_index = hnsw1.merge(hnsw2)
        self._search_index(new_index, data1)
        self._search_index(new_index, data2)
        for i in range(len(data1)):
            self.assertIn(i, new_index)
            self.assertTrue(np.array_equal(new_index[i], data1[i]))
        for i in range(len(data2)):
            self.assertIn(i + len(data1), new_index)
            self.assertTrue(np.array_equal(new_index[i + len(data1)], data2[i]))

    def test_pickle(self):
        data = self._create_random_points()
        hnsw = self._create_index(data)
        import pickle

        hnsw2 = pickle.loads(pickle.dumps(hnsw))
        self.assertEqual(hnsw, hnsw2)

    def test_copy(self):
        data = self._create_random_points()
        hnsw = self._create_index(data)
        hnsw2 = hnsw.copy()
        self.assertEqual(hnsw, hnsw2)

        hnsw.remove(0)
        self.assertTrue(0 not in hnsw)
        self.assertTrue(0 in hnsw2)

    def test_soft_remove_and_pop_and_clean(self):
        data = self._create_random_points()
        hnsw = self._create_index(data)
        # Remove all points except the last one.
        for i in range(len(data) - 1):
            if i % 2 == 0:
                hnsw.remove(i)
            else:
                point = hnsw.pop(i)
                self.assertTrue(np.array_equal(point, data[i]))
            self.assertNotIn(i, hnsw)
            self.assertEqual(len(hnsw), len(data) - i - 1)
            self.assertRaises(KeyError, hnsw.pop, i)
            # Test idempotency.
            hnsw.remove(i)
            hnsw.remove(i)
            hnsw.remove(i)
            results = hnsw.query(data[i], 10)
            # Check graph connectivity.
            expected_result_size = min(10, len(data) - i - 1)
            if len(results) != expected_result_size:
                warnings.warn(
                    f"Issue encountered at i={i} during soft remove unit test: "
                    f"expected {expected_result_size} results, "
                    f"got {len(results)} results. "
                    "Potential graph connectivity issue.",
                    stacklevel=2,
                )
                # NOTE: we are not getting the expected number of results.
                # Try hard remove all previous soft removed points.
                hnsw.clean()
                results = hnsw.query(data[i], 10)
                self.assertEqual(len(results), min(10, len(data) - i - 1))
        # Remove last point.
        hnsw.remove(len(data) - 1)
        self.assertNotIn(len(data) - 1, hnsw)
        self.assertEqual(len(hnsw), 0)
        self.assertRaises(KeyError, hnsw.pop, len(data) - 1)
        self.assertRaises(KeyError, hnsw.remove, len(data) - 1)
        # Test search on empty index.
        self.assertRaises(ValueError, hnsw.query, data[0])
        # Test clean.
        hnsw.clean()
        self.assertEqual(len(hnsw), 0)
        self.assertRaises(KeyError, hnsw.remove, 0)
        self.assertRaises(ValueError, hnsw.query, data[0])

    @pytest.mark.flaky(reruns=3)
    def test_hard_remove_and_pop_and_clean(self):
        data = self._create_random_points()
        hnsw = self._create_index(data)
        # Remove all points except the last one.
        for i in range(len(data) - 1):
            if i % 2 == 0:
                hnsw.remove(i, hard=True)
            else:
                point = hnsw.pop(i, hard=True)
                self.assertTrue(np.array_equal(point, data[i]))
            self.assertNotIn(i, hnsw)
            self.assertEqual(len(hnsw), len(data) - i - 1)
            self.assertRaises(KeyError, hnsw.pop, i)
            self.assertRaises(KeyError, hnsw.remove, i)
            results = hnsw.query(data[i], 10)
            # Check graph connectivity.
            self.assertEqual(len(results), min(10, len(data) - i - 1))
        # Remove last point.
        hnsw.remove(len(data) - 1, hard=True)
        self.assertNotIn(len(data) - 1, hnsw)
        self.assertEqual(len(hnsw), 0)
        self.assertRaises(KeyError, hnsw.pop, len(data) - 1)
        self.assertRaises(KeyError, hnsw.remove, len(data) - 1)
        # Test search on empty index.
        self.assertRaises(ValueError, hnsw.query, data[0])
        # Test clean.
        hnsw.clean()
        self.assertEqual(len(hnsw), 0)
        self.assertRaises(KeyError, hnsw.remove, 0)
        self.assertRaises(ValueError, hnsw.query, data[0])

    def test_popitem_last(self):
        data = self._create_random_points()
        for hard in [True, False]:
            hnsw = self._create_index(data)
            for i in range(len(data)):
                key, point = hnsw.popitem(hard=hard)
                self.assertTrue(np.array_equal(point, data[key]))
                self.assertEqual(key, len(data) - i - 1)
                self.assertTrue(np.array_equal(point, data[len(data) - i - 1]))
                self.assertNotIn(key, hnsw)
                self.assertEqual(len(hnsw), len(data) - i - 1)
            self.assertRaises(KeyError, hnsw.popitem)

    def test_popitem_first(self):
        data = self._create_random_points()
        for hard in [True, False]:
            hnsw = self._create_index(data)
            for i in range(len(data)):
                key, point = hnsw.popitem(last=False, hard=hard)
                self.assertTrue(np.array_equal(point, data[key]))
                self.assertEqual(key, i)
                self.assertTrue(np.array_equal(point, data[i]))
                self.assertNotIn(key, hnsw)
                self.assertEqual(len(hnsw), len(data) - i - 1)
            self.assertRaises(KeyError, hnsw.popitem)

    def test_clear(self):
        data = self._create_random_points()
        hnsw = self._create_index(data)
        hnsw.clear()
        self.assertEqual(len(hnsw), 0)
        self.assertRaises(StopIteration, next, iter(hnsw))
        self.assertRaises(StopIteration, next, iter(hnsw.keys()))
        self.assertRaises(StopIteration, next, iter(hnsw.values()))
        self.assertRaises(KeyError, hnsw.pop, 0)
        self.assertRaises(KeyError, hnsw.__getitem__, 0)
        self.assertRaises(KeyError, hnsw.popitem)
        self.assertRaises(ValueError, hnsw.query, data[0])


class TestHNSWLayerWithReversedEdges(TestHNSW):
    def _create_index(self, vecs, keys=None):
        hnsw = HNSW(
            distance_func=l2_distance,
            m=16,
            ef_construction=100,
            reversed_edges=True,
        )
        self._insert_points(hnsw, vecs, keys)
        return hnsw


class TestHNSWJaccard(TestHNSW):
    def _create_random_points(self, high=50, n=100, dim=10):
        return np.random.randint(0, high, (n, dim))

    def _create_index(self, sets, keys=None):
        hnsw = HNSW(
            distance_func=jaccard_distance,
            m=16,
            ef_construction=100,
        )
        self._insert_points(hnsw, sets, keys)
        return hnsw

    def _search_index(self, index, queries, k=10):
        return super()._search_index_dist(index, queries, jaccard_distance, k)


def minhash_jaccard_distance(x, y) -> float:
    return 1.0 - x.jaccard(y)


class TestHNSWMinHashJaccard(TestHNSW):
    def _create_random_points(self, high=50, n=100, dim=10):
        sets = np.random.randint(0, high, (n, dim))
        return MinHash.bulk(sets, num_perm=128)

    def _create_index(self, minhashes, keys=None):
        hnsw = HNSW(
            distance_func=minhash_jaccard_distance,
            m=16,
            ef_construction=100,
        )
        self._insert_points(hnsw, minhashes, keys)
        return hnsw

    def _search_index(self, index, queries, k=10):
        return super()._search_index_dist(index, queries, minhash_jaccard_distance, k)


class TestHNSWFailedInsert(unittest.TestCase):
    def test_failed_insert_leaves_no_orphan_key_and_retry_succeeds(self):
        for reversed_edges in (False, True):
            with self.subTest(reversed_edges=reversed_edges):
                index = HNSW(lambda a, b: float(np.linalg.norm(a - b)), seed=1, reversed_edges=reversed_edges)
                index.insert("a", np.zeros(2), level=0)
                with self.assertRaises(ValueError):
                    index.insert("b", np.zeros(3), level=0)

                self.assertEqual(list(index), ["a"])
                self.assertNotIn("b", index)
                self.assertEqual(len(index), 1)

                index.insert("b", np.ones(2), level=0)
                results = index.query(np.ones(2), k=2)
                self.assertEqual([k for k, _ in results], ["b", "a"])

    def test_mid_layer_insert_failure_rolls_back_all_layers(self):
        for reversed_edges in (False, True):
            with self.subTest(reversed_edges=reversed_edges):
                fail_on_call = [None]
                call_count = [0]

                def flaky_dist(a, b, _calls=call_count, _fail_at=fail_on_call):
                    _calls[0] += 1
                    if _fail_at[0] is not None and _calls[0] >= _fail_at[0]:
                        raise RuntimeError("distance failure mid-insert")
                    return float(np.linalg.norm(a - b))

                index = HNSW(flaky_dist, seed=1, reversed_edges=reversed_edges)
                index.insert("a", np.array([0.0, 0.0]), level=1)
                index.insert("c", np.array([2.0, 2.0]), level=0)
                before = index.copy()

                # Succeeds on entry-point and layer 1 distance calls, then fails on layer 0.
                call_count[0] = 0
                fail_on_call[0] = 2
                with self.assertRaises(RuntimeError):
                    index.insert("b", np.array([1.0, 1.0]), level=1)

                self.assertNotIn("b", index)
                self.assertEqual(index, before)

                fail_on_call[0] = None
                index.insert("b", np.array([1.0, 1.0]), level=1)
                results = index.query(np.array([1.0, 1.0]), k=3)
                self.assertEqual(results[0][0], "b")
                self.assertEqual({k for k, _ in results}, {"a", "b", "c"})

    def test_failed_update_preserves_existing_and_soft_deleted_state(self):
        for reversed_edges in (False, True):
            with self.subTest(reversed_edges=reversed_edges):
                index = HNSW(lambda a, b: float(np.linalg.norm(a - b)), seed=1, reversed_edges=reversed_edges)
                index.insert("a", np.zeros(2), level=0)
                index.insert("b", np.ones(2), level=0)
                before = index.copy()

                with self.assertRaises(ValueError):
                    index.insert("b", np.zeros(3), level=0)
                self.assertEqual(index, before)
                self.assertEqual([k for k, _ in index.query(np.ones(2), k=2)], ["b", "a"])

                index.remove("b")
                before_soft = index.copy()
                with self.assertRaises(ValueError):
                    index.insert("b", np.zeros(3), level=0)
                self.assertNotIn("b", index)
                self.assertEqual(index, before_soft)

    def test_failed_default_level_insert_restores_random_state(self):
        for reversed_edges in (False, True):
            with self.subTest(reversed_edges=reversed_edges):
                index = HNSW(lambda a, b: float(np.linalg.norm(a - b)), seed=1, reversed_edges=reversed_edges)
                index.insert("a", np.zeros(2))
                untouched = index.copy()

                with self.assertRaises(ValueError):
                    index.insert("b", np.zeros(3))

                self.assertNotIn("b", index)
                self.assertEqual(index, untouched)

                for next_key, vec in (("c", np.ones(2)), ("d", np.array([2.0, 2.0]))):
                    index.insert(next_key, vec)
                    untouched.insert(next_key, vec)

                self.assertEqual(len(index._graphs), len(untouched._graphs))
                self.assertEqual(index, untouched)

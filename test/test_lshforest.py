import pickle
import unittest
from unittest.mock import patch

import numpy as np

from datasketch import WeightedMinHash, WeightedMinHashGenerator
from datasketch.lshforest import MinHashLSHForest
from datasketch.minhash import MinHash


class TestMinHashLSHForest(unittest.TestCase):
    def _setup(self):
        d = "abcdefghijklmnopqrstuvwxyz"
        data = {}
        forest = MinHashLSHForest()
        for i in range(len(d) - 2):
            key = d[i]
            m = MinHash()
            j = i + 3
            for s in d[i:j]:
                m.update(s.encode("utf8"))
            data[key] = m
            forest.add(key, m)
        self.assertTrue(forest.is_empty())
        for t in forest.hashtables:
            self.assertTrue(len(t) >= 1)
            items = []
            for H in t:
                items.extend(t[H])
            for key in data:
                self.assertTrue(key in items)
        for key in data:
            self.assertTrue(key in forest)
        for key in forest.keys:
            for i, H in enumerate(forest.keys[key]):
                self.assertTrue(key in forest.hashtables[i][H])
        self.assertRaises(ValueError, forest.add, "a", data["a"])
        forest.index()
        self.assertFalse(forest.is_empty())
        self.assertRaises(ValueError, forest.add, "a", data["a"])
        return forest, data

    def test__H(self):
        """Check _H output consistent bytes length given
        the same concatenated hash value size.
        """
        for l in range(2, 128 + 1, 16):
            forest = MinHashLSHForest(num_perm=128, l=l)
            m = MinHash()
            m.update(b"abcdefg")
            m.update(b"1234567")
            forest.add("m", m)
            sizes = [len(H) for ht in forest.hashtables for H in ht]
            self.assertTrue(all(sizes[0] == s for s in sizes))

    def test_init(self):
        forest = MinHashLSHForest()
        self.assertTrue(forest.is_empty())

    def test_query(self):
        forest, data = self._setup()
        for key in data:
            results = forest.query(data[key], 10)
            self.assertIn(key, results)

    def test_expanding_prefix_reads_each_bucket_once(self):
        forest = MinHashLSHForest(num_perm=4, l=1)
        visits = []

        class Bucket(list):
            def __iter__(self):
                visits.append(self[0])
                return super().__iter__()

        query = MinHash(hashvalues=np.array([1, 2, 3, 4]), scheme="affine32")
        forest.add("exact", query)
        forest.add("before", MinHash(hashvalues=np.array([1, 2, 3, 0]), scheme="affine32"))
        forest.add("after", MinHash(hashvalues=np.array([1, 2, 3, 9]), scheme="affine32"))
        forest.index()
        for band, keys in forest.hashtables[0].items():
            forest.hashtables[0][band] = Bucket(keys)

        self.assertEqual(set(forest.query(query, 4)), {"exact", "before", "after"})
        self.assertEqual(visits, ["exact", "before", "after"])

    def test_query_ranked(self):
        for scheme in ("affine32", "affine64", "legacy"):
            forest = MinHashLSHForest(num_perm=7, l=2)

            def sketch(rows, sketch_scheme=scheme):
                return MinHash(hashvalues=np.array(rows), scheme=sketch_scheme)

            query = sketch([1, 2, 3, 4, 5, 6, 7])
            forest.add("first", sketch([1, 2, 3, 8, 8, 8, 7]))
            forest.add(2, sketch([1, 2, 8, 4, 5, 6, 8]))
            self.assertEqual(forest.query_ranked(query, 1), [])
            forest.index()
            self.assertEqual(forest.query_ranked(query, 1, num_candidates=1), [("first", 0.5)])
            self.assertEqual(forest.query_ranked(query, 1), [(2, 5 / 6)])
            self.assertEqual(forest.query_ranked(query, 4, num_candidates=4), [(2, 5 / 6), ("first", 0.5)])
            with self.assertRaises(ValueError):
                forest.query_ranked(query, 0)
            with self.assertRaises(ValueError):
                forest.query_ranked(query, 2, num_candidates=1)

    def test_keys_added_after_index_wait_for_next_index(self):
        m = MinHash(num_perm=16)
        m.update(b"apple")
        forest = MinHashLSHForest(num_perm=16, l=2)
        forest.add("first", m)
        forest.index()
        # "later" shares every band with "first", so its bands are already
        # in the sorted index, but it must stay hidden until index() runs.
        forest.add("later", m)
        self.assertEqual(forest.query(m, 10), ["first"])
        self.assertEqual([key for key, _ in forest.query_ranked(m, 10)], ["first"])
        forest = pickle.loads(pickle.dumps(forest))
        self.assertEqual(forest.query(m, 10), ["first"])
        forest.index()
        self.assertEqual(sorted(forest.query(m, 10)), ["first", "later"])
        self.assertEqual(sorted(key for key, _ in forest.query_ranked(m, 10)), ["first", "later"])

    def test_forest_pickled_before_unindexed_tracking_still_works(self):
        forest, data = self._setup()
        # Unpickling restores __dict__ without __init__, so a forest pickled by
        # an older version has no _unindexed_keys attribute.
        forest.__dict__.pop("_unindexed_keys", None)
        forest = pickle.loads(pickle.dumps(forest))
        self.assertIn("a", forest.query(data["a"], 10))
        forest.add("copy", data["a"])
        results = forest.query(data["a"], len(data) + 1)
        self.assertIn("a", results)
        self.assertNotIn("copy", results)
        forest.index()
        self.assertIn("copy", forest.query(data["a"], len(data) + 1))

    def test_unindexed_keys_do_not_count_toward_k(self):
        def sketch(rows):
            return MinHash(hashvalues=np.array(rows), scheme="legacy")

        forest = MinHashLSHForest(num_perm=2, l=2)
        forest.add("a", sketch([1, 5]))
        forest.add("b", sketch([2, 6]))
        forest.index()
        # Shares the first band with "a", so it is met before "b".
        forest.add("pending", sketch([1, 9]))
        query = sketch([1, 6])
        self.assertEqual(sorted(forest.query(query, 2)), ["a", "b"])
        self.assertEqual(sorted(key for key, _ in forest.query_ranked(query, 2, num_candidates=2)), ["a", "b"])

    def test_get_minhash_hashvalues(self):
        forest, data = self._setup()
        for key in data:
            minhash_ori = data[key]
            hashvalues = forest.get_minhash_hashvalues(key)
            minhash_retrieved = MinHash(seed=minhash_ori.seed, hashvalues=hashvalues, scheme=minhash_ori.scheme)
            retrieved_hashvalues = minhash_retrieved.hashvalues
            self.assertEqual(len(hashvalues), len(retrieved_hashvalues))
            self.assertEqual(minhash_retrieved.jaccard(minhash_ori), 1.0)
            for i in range(len(retrieved_hashvalues)):
                self.assertEqual(hashvalues[i], retrieved_hashvalues[i])

    def test_get_minhash_hashvalues_rejects_corrupt_segments(self):
        forest, data = self._setup()
        key = next(iter(data))
        segments = forest.keys[key]
        # Truncated first segment: no longer a whole number of hash values
        # of a supported width, must not be silently reinterpreted.
        forest.keys[key] = [segments[0][:-3], *segments[1:]]
        with self.assertRaises(ValueError):
            forest.get_minhash_hashvalues(key)
        # First segment intact but a later one truncated: inconsistent sizes.
        forest.keys[key] = [*segments[:-1], segments[-1][: len(segments[-1]) // 2]]
        with self.assertRaises(ValueError):
            forest.get_minhash_hashvalues(key)
        forest.keys[key] = segments

    def test_pickle(self):
        forest, _ = self._setup()
        forest2 = pickle.loads(pickle.dumps(forest))
        self.assertEqual(forest.hashtables, forest2.hashtables)
        self.assertEqual(forest.keys, forest2.keys)
        self.assertEqual(forest.l, forest2.l)
        self.assertEqual(forest.k, forest2.k)
        self.assertEqual(forest.hashranges, forest2.hashranges)


class TestWeightedMinHashLSHForest(unittest.TestCase):
    def test_query_ranked_rejects_mismatched_row_width(self):
        # These zero-valued rows share a byte prefix despite different widths.
        forest = MinHashLSHForest(num_perm=4, l=2)
        forest.add("stored", WeightedMinHash(1, np.zeros((4, 2), dtype=np.int64)))
        forest.index()
        query = WeightedMinHash(1, np.zeros((4, 2), dtype=np.int32))
        self.assertEqual(forest.query(query, 1), ["stored"])
        with self.assertRaisesRegex(ValueError, "same hash row format"):
            forest.query_ranked(query, 1)

    def test_ranked_scores_compare_both_components(self):
        query = WeightedMinHash(1, np.array([[2, 1], [3, -1], [1, 0], [4, 0]]))
        other = WeightedMinHash(1, np.array([[2, 1], [3, 0], [2, 0], [4, 0]]))
        forest = MinHashLSHForest(num_perm=4, l=2)
        forest.add("other", other)
        forest.add(1, query)
        forest.index()
        self.assertEqual(forest.query_ranked(query, 2), [(1, 1.0), ("other", query.jaccard(other))])

    def _setup(self):
        freqs = np.random.randint(1, 100, (100, 100))
        data = {}
        forest = MinHashLSHForest()
        mg = WeightedMinHashGenerator(100, sample_size=128)
        for i in range(len(freqs)):
            m = mg.minhash(freqs[i])
            forest.add(i, m)
            data[i] = m
        self.assertTrue(forest.is_empty())
        for t in forest.hashtables:
            self.assertTrue(len(t) >= 1)
            items = []
            for H in t:
                items.extend(t[H])
            for key in data:
                self.assertTrue(key in items)
        for key in data:
            self.assertTrue(key in forest)
        for key in forest.keys:
            for i, H in enumerate(forest.keys[key]):
                self.assertTrue(key in forest.hashtables[i][H])

        self.assertRaises(ValueError, forest.add, 5, data[5])

        forest.index()
        self.assertFalse(forest.is_empty())

        self.assertRaises(ValueError, forest.add, 5, data[5])
        return forest, data

    def test__H(self):
        """Check _H output consistent bytes length given
        the same concatenated hash value size.
        """
        mg = WeightedMinHashGenerator(100, sample_size=128)
        for l in range(2, mg.sample_size + 1, 16):
            m = mg.minhash(np.random.randint(1, 99999999, 100))
            forest = MinHashLSHForest(num_perm=128, l=l)
            forest.add("m", m)
            sizes = [len(H) for ht in forest.hashtables for H in ht]
            self.assertTrue(all(sizes[0] == s for s in sizes))

    def test_query(self):
        forest, data = self._setup()
        for key in data:
            results = forest.query(data[key], 10)
            self.assertIn(key, results)

    def test_pickle(self):
        forest, _ = self._setup()
        forest2 = pickle.loads(pickle.dumps(forest))
        self.assertEqual(forest.hashtables, forest2.hashtables)
        self.assertEqual(forest.keys, forest2.keys)
        self.assertEqual(forest.l, forest2.l)
        self.assertEqual(forest.k, forest2.k)
        self.assertEqual(forest.hashranges, forest2.hashranges)

    def test_failed_add_does_not_poison_scheme(self):
        m_affine = MinHash(num_perm=16, scheme="affine32")
        m_affine.update(b"a")
        m_legacy = MinHash(num_perm=16, scheme="legacy")
        m_legacy.update(b"b")

        forest = MinHashLSHForest(num_perm=16, l=4)
        with (
            patch.object(forest, "_H", side_effect=ValueError("hash failed")),
            self.assertRaisesRegex(ValueError, "hash failed"),
        ):
            forest.add("bad", m_affine)
        self.assertIsNone(forest._minhash_scheme)
        self.assertNotIn("bad", forest)
        forest.add("ok", m_legacy)
        self.assertEqual(forest._minhash_scheme, "legacy")
        with self.assertRaises(ValueError):
            forest.add("other", m_affine)


if __name__ == "__main__":
    unittest.main()

import pickle
import tracemalloc
import typing
import unittest
import warnings
from unittest.mock import patch

import numpy as np
import scipy as sp
import scipy.sparse

from datasketch.weighted_minhash import WeightedMinHash, WeightedMinHashGenerator, _narrows_to_float32


class TestWeightedMinHash(unittest.TestCase):
    def test_jaccard_compares_whole_pairs(self):
        a = WeightedMinHash(1, np.array([[2, -1], [3, 0], [4, 1], [5, 2]], dtype=np.int32))
        b = WeightedMinHash(1, np.array([[2, -1], [3, 1], [7, 1], [6, 0]], dtype=">i8"))
        self.assertEqual(a.jaccard(b), 0.25)
        self.assertEqual(b.jaccard(a), 0.25)
        self.assertEqual(a.jaccard(a), 1.0)

    def test_jaccard_does_not_broadcast_rows(self):
        a = WeightedMinHash(1, np.array([[1, 1], [2, 2]]))
        b = WeightedMinHash(1, np.array([[1], [2]]))
        self.assertEqual(a.jaccard(b), 0.0)

    def test_pickle(self):
        mg = WeightedMinHashGenerator(4, 10, 1)
        m = mg.minhash([1, 2, 3, 4])
        p = pickle.loads(pickle.dumps(m))
        self.assertEqual(p.seed, m.seed)
        self.assertTrue(np.array_equal(p.hashvalues, m.hashvalues))


class TestWeightedMinHashGenerator(unittest.TestCase):
    def test_init(self):
        mg = WeightedMinHashGenerator(2, 4, 1)
        self.assertEqual(len(mg.rs), 4)
        self.assertEqual(len(mg.ln_cs), 4)
        self.assertEqual(len(mg.betas), 4)
        self.assertEqual(mg.seed, 1)
        self.assertEqual(mg.sample_size, 4)

    def test_init_rejects_nonpositive_sample_size(self):
        for sample_size in (0, -1):
            with self.subTest(sample_size=sample_size), self.assertRaises(ValueError):
                WeightedMinHashGenerator(2, sample_size)

    def test_init_accepts_sample_size_one(self):
        mg = WeightedMinHashGenerator(2, 1)
        m = mg.minhash([1, 1])
        self.assertEqual(len(m), 1)
        self.assertEqual(m.jaccard(m), 1.0)

    def test_minhash(self):
        mg = WeightedMinHashGenerator(2, 4, 1)
        m = mg.minhash([1, 3])
        self.assertIsInstance(m, WeightedMinHash)
        self.assertEqual(len(m.hashvalues), 4)
        self.assertEqual(len(m), 4)
        self.assertTrue(m.hashvalues.dtype == int)

    def test_minhash_blocks_match_single_samples(self):
        def one_by_one(mg, v):
            # Algorithm 1 of the paper for one sample after the other.
            nonzero = np.flatnonzero(v)
            log_weights = np.log(v[nonzero].astype(np.float32))
            expected = []
            for r, beta, ln_c in zip(mg.rs[:, nonzero], mg.betas[:, nonzero], mg.ln_cs[:, nonzero]):
                t = np.floor(log_weights / r + beta)
                k = np.argmin(ln_c - (t - beta) * r - r)
                expected.append((nonzero[k], int(t[k])))
            return expected

        rng = np.random.RandomState(3)
        for dim, sample_size in ((1, 1), (1, 130), (7, 128), (100, 33), (600, 5)):
            mg = WeightedMinHashGenerator(dim, sample_size, seed=4)
            dense = rng.uniform(0.01, 50, dim)
            some_zeros = np.where(rng.uniform(size=dim) < 0.6, 0, dense)
            some_zeros[dim // 2] = 1e-30
            for v in (dense, some_zeros):
                expected = one_by_one(mg, v)
                # From one sample per block to all samples in one block.
                for block_values in (1, dim, 3 * dim + 1, sample_size * dim, 1 << 16):
                    with (
                        self.subTest(dim=dim, sample_size=sample_size, block_values=block_values),
                        patch("datasketch.weighted_minhash._BLOCK_VALUES", block_values),
                        warnings.catch_warnings(),
                    ):
                        warnings.simplefilter("error")
                        np.testing.assert_array_equal(mg.minhash(v).hashvalues, expected)
                        np.testing.assert_array_equal(mg.minhash(sp.sparse.csr_matrix(v)).hashvalues, expected)

    def test_minhash_does_not_mutate_float32_input(self):
        mg = WeightedMinHashGenerator(3, 4, 1)
        v = np.array([1, 0, 3], dtype=np.float32)
        expected = v.copy()
        mg.minhash(v)
        np.testing.assert_array_equal(v, expected)

    def test_minhash_rejects_multidimensional_dense_input(self):
        mg = WeightedMinHashGenerator(2, 8, 1)
        for vector in (np.array([[1], [2]]), np.array([[1, 2]]), [[1], [2]]):
            with self.subTest(shape=np.asarray(vector).shape), self.assertRaisesRegex(ValueError, "one-dimensional"):
                mg.minhash(vector)

        self.assertEqual(mg.minhash(np.array([1, 2])), mg.minhash([1, 2]))

    def test_minhash_sparse_formats(self):
        mg = WeightedMinHashGenerator(4, 32, 17)
        dense = np.array([1.0, 0.0, 3.5, 0.0], dtype=np.float32)
        expected = mg.minhash(dense)
        row_dense = dense.reshape(1, -1)
        col_dense = dense.reshape(-1, 1)
        candidates = [
            sp.sparse.csr_matrix(row_dense),
            sp.sparse.csc_matrix(row_dense),
            sp.sparse.coo_matrix(row_dense),
            sp.sparse.csr_matrix(col_dense),
            sp.sparse.csr_array(row_dense),
            sp.sparse.csr_array(dense),
            sp.sparse.coo_array(dense),
        ]
        for vec in candidates:
            with self.subTest(kind=type(vec).__name__, shape=vec.shape):
                self.assertEqual(mg.minhash(vec), expected)

    def test_minhash_sparse_explicit_zeros_and_duplicates_not_mutated(self):
        mg = WeightedMinHashGenerator(4, 32, 17)
        expected = mg.minhash([0, 3, 0, 2])
        coo = sp.sparse.coo_matrix(
            ([0.0, 1.0, 2.0, 2.0], ([0, 0, 0, 0], [0, 1, 1, 3])),
            shape=(1, 4),
            dtype=np.float32,
        )
        orig_data = coo.data.copy()
        orig_nnz = coo.nnz
        self.assertEqual(mg.minhash(coo), expected)
        self.assertEqual(coo.nnz, orig_nnz)
        np.testing.assert_array_equal(coo.data, orig_data)

    def test_minhash_sparse_integer_duplicates_do_not_overflow(self):
        mg = WeightedMinHashGenerator(3, 32, 17)
        expected = mg.minhash([0, 256, 0])
        weights = np.array([128, 128], dtype=np.uint8)
        vectors = {
            "coo": sp.sparse.coo_matrix((weights, ([0, 0], [1, 1])), shape=(1, 3)),
            "csr": sp.sparse.csr_matrix((weights, [1, 1], [0, 2]), shape=(1, 3)),
        }
        for fmt, vec in vectors.items():
            with self.subTest(fmt=fmt):
                self.assertFalse(vec.has_canonical_format)
                self.assertEqual(mg.minhash(vec), expected)
                self.assertEqual(vec.format, fmt)
                self.assertEqual(vec.dtype, np.uint8)
                self.assertFalse(vec.has_canonical_format)
                np.testing.assert_array_equal(vec.data, [128, 128])
                coo = vec.tocoo()
                np.testing.assert_array_equal(coo.row, [0, 0])
                np.testing.assert_array_equal(coo.col, [1, 1])

    def test_minhash_sparse_float64_underflow_to_zero(self):
        mg = WeightedMinHashGenerator(4, 32, 17)
        dense_mixed = np.array([1e-50, 0.0, 2.0, 0.0], dtype=np.float64)
        expected = mg.minhash(dense_mixed)
        sparse_mixed = sp.sparse.csr_matrix(dense_mixed.reshape(1, -1))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertEqual(mg.minhash(sparse_mixed), expected)
        self.assertEqual(caught, [])

        sparse_all_underflow = sp.sparse.csr_matrix(np.array([[1e-50, 0.0, 0.0, 0.0]], dtype=np.float64))
        with self.assertRaises(ValueError):
            mg.minhash(sparse_all_underflow)

    def test_minhash_sparse_validates_logical_weights(self):
        mg = WeightedMinHashGenerator(3, 8, 1)
        for bad in (-1, -1e-50, np.nan, np.inf, -np.inf):
            with self.subTest(weight=bad), self.assertRaises(ValueError):
                mg.minhash(sp.sparse.csr_matrix([[1.0, bad, 2.0]]))

        cancelled = sp.sparse.coo_matrix(([1.0, -1e-50, 1e-50], ([0, 0, 0], [0, 1, 1])), shape=(1, 3))
        self.assertEqual(mg.minhash(cancelled), mg.minhash([1, 0, 0]))
        with self.assertRaisesRegex(ValueError, "finite"):
            mg.minhash(sp.sparse.csr_matrix(([2e38, 2e38], [1, 1], [0, 2]), shape=(1, 3)))

    def test_minhash_sparse_invalid_inputs(self):
        mg = WeightedMinHashGenerator(3, 8, 1)
        with self.assertRaises(ValueError):
            mg.minhash(sp.sparse.csr_matrix((1, 3), dtype=np.float32))
        with self.assertRaises(ValueError):
            mg.minhash(sp.sparse.coo_matrix(([0.0], ([0], [1])), shape=(1, 3), dtype=np.float32))
        with self.assertRaises(ValueError):
            mg.minhash(sp.sparse.csr_matrix([[1, 2, 3, 4]]))
        with self.assertRaises(ValueError):
            mg.minhash(sp.sparse.csr_matrix([[1, 2, 3], [4, 5, 6]]))

    def test_minhash_many_dense_onerow(self):
        mg = WeightedMinHashGenerator(2, 4, 1)
        m_list = mg.minhash_many(np.array([1, 3]).reshape(1, 2))
        self.assertIsInstance(m_list, list)
        self.assertEqual(len(m_list), 1)
        self.assertIsInstance(m_list[0], WeightedMinHash)
        self.assertEqual(len(m_list[0].hashvalues), 4)
        self.assertEqual(len(m_list[0]), 4)
        self.assertTrue(m_list[0].hashvalues.dtype == int)

    def test_minhash_many_dense_tworows(self):
        mg = WeightedMinHashGenerator(2, 4, 1)
        m_list = mg.minhash_many(np.array([[1, 3], [1, 3]]))
        self.assertIsInstance(m_list, list)
        self.assertEqual(len(m_list), 2)
        for m in m_list:
            self.assertIsInstance(m, WeightedMinHash)
            self.assertEqual(len(m.hashvalues), 4)
            self.assertEqual(len(m), 4)
            self.assertTrue(m.hashvalues.dtype == int)

    def test_minhash_many_dense_tworows_with_null(self):
        mg = WeightedMinHashGenerator(2, 4, 1)
        m_list = mg.minhash_many(np.array([[1, 3], [0, 0]]))
        self.assertIsInstance(m_list, list)
        self.assertEqual(len(m_list), 2)

        m = m_list[0]
        self.assertIsInstance(m, WeightedMinHash)
        self.assertEqual(len(m.hashvalues), 4)
        self.assertEqual(len(m), 4)
        self.assertTrue(m.hashvalues.dtype == int)

        self.assertIs(m_list[1], None)

    def test_minhash_many_sparse_onerow(self):
        mg = WeightedMinHashGenerator(2, 4, 1)
        X = sp.sparse.csr_matrix(np.array([1, 3]).reshape(1, 2))
        m_list = mg.minhash_many(X)
        self.assertIsInstance(m_list, list)
        self.assertEqual(len(m_list), 1)
        self.assertIsInstance(m_list[0], WeightedMinHash)
        self.assertEqual(len(m_list[0].hashvalues), 4)
        self.assertEqual(len(m_list[0]), 4)
        self.assertTrue(m_list[0].hashvalues.dtype == int)

    def test_minhash_many_sparse_tworows(self):
        mg = WeightedMinHashGenerator(2, 4, 1)
        X = sp.sparse.csr_matrix(np.array([[1, 3], [1, 3]]))
        m_list = mg.minhash_many(X)
        self.assertIsInstance(m_list, list)
        self.assertEqual(len(m_list), 2)
        for m in m_list:
            self.assertIsInstance(m, WeightedMinHash)
            self.assertEqual(len(m.hashvalues), 4)
            self.assertEqual(len(m), 4)
            self.assertTrue(m.hashvalues.dtype == int)

    def test_minhash_many_sparse_tworows_with_null(self):
        mg = WeightedMinHashGenerator(2, 4, 1)
        X = sp.sparse.csr_matrix(np.array([[1, 3], [0, 0]]))
        m_list = mg.minhash_many(X)
        self.assertIsInstance(m_list, list)
        self.assertEqual(len(m_list), 2)

        m = m_list[0]
        self.assertIsInstance(m, WeightedMinHash)
        self.assertEqual(len(m.hashvalues), 4)
        self.assertEqual(len(m), 4)
        self.assertTrue(m.hashvalues.dtype == int)

        self.assertIs(m_list[1], None)

    def test_minhash_many_sparse_explicit_zeros(self):
        mg = WeightedMinHashGenerator(3, 32, 17)
        for empty_row in range(3):
            dense = np.array([[1, 0, 3], [0, 2, 0]], dtype=np.float32)
            dense = np.insert(dense, empty_row, 0, axis=0)
            expected = mg.minhash_many(dense)
            rows, cols = np.indices(dense.shape)
            stored = sp.sparse.coo_matrix((dense.ravel(), (rows.ravel(), cols.ravel())), shape=dense.shape)
            for fmt in ("csr", "csc", "coo"):
                with self.subTest(empty_row=empty_row, fmt=fmt):
                    matrix = stored.asformat(fmt)
                    original = matrix.copy()
                    actual = mg.minhash_many(matrix)
                    self.assertEqual(actual, expected)
                    self.assertIsNone(actual[empty_row])
                    self.assertEqual(matrix.nnz, original.nnz)
                    np.testing.assert_array_equal(matrix.data, original.data)
                    np.testing.assert_array_equal(matrix.toarray(), original.toarray())

    def test_minhash_many_noncanonical_csr(self):
        mg = WeightedMinHashGenerator(3, 32, 17)
        # Unsorted duplicate coordinates sum to a positive weight in row 0
        # and cancel out in row 1. Row 2 contains an explicit zero.
        matrix = sp.sparse.csr_matrix(
            ([2, 3, 1, 4, -4, 0, 2], [2, 0, 2, 1, 1, 0, 1], [0, 3, 5, 6, 7]), shape=(4, 3), dtype=np.float32
        )
        original = matrix.copy()
        expected = mg.minhash_many(matrix.toarray())

        with np.errstate(divide="raise", invalid="raise"):
            actual = mg.minhash_many(matrix)

        self.assertEqual(actual, expected)
        self.assertIsNone(actual[1])
        self.assertIsNone(actual[2])
        np.testing.assert_array_equal(matrix.data, original.data)
        np.testing.assert_array_equal(matrix.indices, original.indices)
        np.testing.assert_array_equal(matrix.indptr, original.indptr)

    def test_minhash_many_duplicate_coo_counts(self):
        mg = WeightedMinHashGenerator(3, 32, 17)
        for dtype, count in ((np.uint8, 128), (np.int8, 100)):
            with self.subTest(dtype=dtype):
                matrix = sp.sparse.coo_matrix(([count, count], ([0, 0], [2, 2])), shape=(2, 3), dtype=dtype)
                expected = mg.minhash_many(np.array([[0, 0, 2 * count], [0, 0, 0]], dtype=np.float32))
                with np.errstate(divide="raise", invalid="raise"):
                    actual = mg.minhash_many(matrix)

                self.assertEqual(actual, expected)
                self.assertEqual(matrix.dtype, dtype)
                np.testing.assert_array_equal(matrix.data, [count, count])

    def test_minhash_many_batches_match_minhash(self):
        mg = WeightedMinHashGenerator(40, 16, seed=7)
        rng = np.random.RandomState(5)
        X = np.where(rng.uniform(size=(30, 40)) < 0.3, rng.uniform(0.01, 9, (30, 40)), 0)
        # Empty rows at the start, in the middle and at the end, and one full row.
        X[[0, 1, 9, 10, 11, 20, 29]] = 0
        X[15] = 3
        expected = [mg.minhash(row) if row.any() else None for row in X]
        # From one row per batch to all rows in one batch.
        for batch_values in (1, 16 * 13, 16 * 39, 16 * 40, 16 * 41, 16 * 200, 1 << 22):
            with (
                self.subTest(batch_values=batch_values),
                patch("datasketch.weighted_minhash._BATCH_VALUES", batch_values),
            ):
                self.assertEqual(mg.minhash_many(X), expected)
                self.assertEqual(mg.minhash_many(sp.sparse.csr_matrix(X)), expected)

    def test_minhash_many_accepts_narrow_numpy_sample_size(self):
        rows = np.ones((2, 3))
        for dtype in (np.int8, np.uint8):
            with self.subTest(dtype=dtype):
                generator = WeightedMinHashGenerator(3, dtype(8))
                self.assertEqual(generator.minhash_many(rows), [generator.minhash(row) for row in rows])

    def test_sparse_row_larger_than_a_batch(self):
        mg = WeightedMinHashGenerator(4096, 128, seed=4)
        row = np.arange(4096, dtype=np.float32)
        row[::4] = 0
        expected = mg.minhash(row)
        sparse = sp.sparse.csr_matrix(row)
        rows = sp.sparse.vstack([sparse, sparse.multiply(0), sparse], format="csr")
        with (
            patch("datasketch.weighted_minhash._BATCH_VALUES", 1 << 16),
            patch("datasketch.weighted_minhash._BLOCK_VALUES", 1 << 15),
        ):
            tracemalloc.start()
            try:
                self.assertEqual(mg.minhash(sparse), expected)
                self.assertEqual(mg.minhash_many(rows), [expected, None, expected])
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
        # Three full gathers would take 128 * 3072 * 3 * 4 bytes before hashing.
        self.assertLess(peak, 4_000_000)

    def test_minhash_many_memory_does_not_grow_with_rows(self):
        mg = WeightedMinHashGenerator(100, 128)
        X = sp.sparse.csr_matrix(np.ones((2500, 100), dtype=np.float32))
        tracemalloc.start()
        try:
            mg.minhash_many(X)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        # One float32 array for all rows and samples has 128 MB, and several are needed.
        self.assertLess(peak, 200e6)

    def test_minhash_many_empty_batches(self):
        mg = WeightedMinHashGenerator(3, 32, 17)
        for shape in ((2, 3), (0, 3)):
            dense = np.zeros(shape, dtype=np.float32)
            rows, cols = np.indices(shape)
            stored = sp.sparse.coo_matrix((dense.ravel(), (rows.ravel(), cols.ravel())), shape=shape)
            matrices = [dense, sp.sparse.csr_matrix(dense), stored.tocsr(), stored.tocsc(), stored]
            for matrix in matrices:
                with self.subTest(shape=shape, kind=type(matrix).__name__):
                    self.assertEqual(mg.minhash_many(matrix), [None] * shape[0])

    def test_minhash_and_minhash_many_reject_negative_weights(self):
        mg = WeightedMinHashGenerator(3, 16, 7)
        with self.assertRaises(ValueError):
            mg.minhash(np.array([-1.0, 2.0, 3.0], dtype=np.float32))
        with self.assertRaises(ValueError):
            mg.minhash_many(np.array([[1.0, 2.0, 3.0], [-0.5, 2.0, 3.0]], dtype=np.float32))
        with self.assertRaises(ValueError):
            mg.minhash_many(sp.sparse.csr_matrix([[1.0, -0.5, 3.0]], dtype=np.float32))

    def test_minhash_and_minhash_many_reject_negative_weights_before_float32(self):
        mg = WeightedMinHashGenerator(3, 16, 7)
        weights = np.array([1.0, -1e-50, 2.0], dtype=np.float64)

        for vector in (weights, weights.tolist()):
            with (
                self.subTest(vector=type(vector).__name__),
                self.assertRaisesRegex(ValueError, "Input weights must be non-negative"),
            ):
                mg.minhash(vector)

        dense = weights.reshape(1, -1)
        for matrix in (dense, sp.sparse.coo_matrix(dense), sp.sparse.csr_matrix(dense), sp.sparse.csc_matrix(dense)):
            with (
                self.subTest(matrix=type(matrix).__name__),
                self.assertRaisesRegex(ValueError, "Input weights must be non-negative"),
            ):
                mg.minhash_many(matrix)

        neg_sum = sp.sparse.csr_matrix(([1.0, -2e-50, 1e-50, 2.0], [0, 1, 1, 2], [0, 4]), shape=(1, 3))
        with self.assertRaisesRegex(ValueError, "Input weights must be non-negative"):
            mg.minhash_many(neg_sum)

        cancellation = sp.sparse.coo_matrix(([1.0, -1e-50, 1e-50, 2.0], ([0] * 4, [0, 1, 1, 2])), shape=(1, 3))
        expected = mg.minhash_many(np.array([[1.0, 0.0, 2.0]]))
        self.assertEqual(mg.minhash_many(cancellation), expected)
        np.testing.assert_array_equal(cancellation.data, [1.0, -1e-50, 1e-50, 2.0])

    def test_minhash_and_minhash_many_reject_nonfinite_weights(self):
        mg = WeightedMinHashGenerator(3, 16, 7)
        for bad in (np.nan, np.inf, -np.inf):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    mg.minhash(np.array([1.0, bad, 3.0], dtype=np.float32))
                with self.assertRaises(ValueError):
                    mg.minhash_many(np.array([[1.0, bad, 3.0]], dtype=np.float32))
                with self.assertRaises(ValueError):
                    mg.minhash_many(sp.sparse.csr_matrix([[1.0, bad, 3.0]], dtype=np.float32))

    def test_minhash_many_rejects_nonfinite_duplicate_weight_sum(self):
        mg = WeightedMinHashGenerator(3, 16, 7)
        weights = np.array([2e38, 2e38], dtype=np.float32)
        matrix = sp.sparse.csr_matrix((weights.copy(), [1, 1], [0, 2]), shape=(1, 3))
        self.assertFalse(matrix.has_canonical_format)

        with self.assertRaisesRegex(ValueError, "Input weights must be finite"):
            mg.minhash_many(matrix)

        self.assertFalse(matrix.has_canonical_format)
        np.testing.assert_array_equal(matrix.data, weights)
        np.testing.assert_array_equal(matrix.indices, [1, 1])

    def test_minhash_many_matches_minhash_for_nonnegative_vectors(self):
        rng = np.random.RandomState(42)
        mg = WeightedMinHashGenerator(20, 32, 1)
        X = rng.uniform(0.0, 10.0, (25, 20)).astype(np.float32)
        X[rng.rand(25, 20) < 0.4] = 0.0
        X[0, 0] = 1.0
        single = [mg.minhash(row) for row in X]
        self.assertEqual(mg.minhash_many(X), single)
        self.assertEqual(mg.minhash_many(sp.sparse.csr_matrix(X)), single)
        self.assertEqual(mg.minhash_many(sp.sparse.csr_array(X)), single)

    def test_minhash_many_sparse_array_formats(self):
        mg = WeightedMinHashGenerator(4, 32, 17)
        dense = np.array([[1.0, 0.0, 3.5, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 4.0]], dtype=np.float32)
        expected = mg.minhash_many(dense)
        constructors = (
            sp.sparse.csr_array,
            sp.sparse.csc_array,
            sp.sparse.coo_array,
            sp.sparse.lil_array,
            sp.sparse.dok_array,
            sp.sparse.bsr_array,
            sp.sparse.dia_array,
        )
        for cls in constructors:
            with self.subTest(kind=cls.__name__):
                arr = cls(dense)
                actual = mg.minhash_many(arr)
                self.assertEqual(actual, expected)
                self.assertIsNone(actual[1])

    def test_minhash_many_sparse_array_validation_and_nonmutation(self):
        mg = WeightedMinHashGenerator(3, 32, 17)
        # Non-canonical duplicate coordinates, cancellation, and explicit zero must not mutate input.
        arr = sp.sparse.csr_array(
            ([2, 3, 1, 4, -4, 0, 2], [2, 0, 2, 1, 1, 0, 1], [0, 3, 5, 6, 7]), shape=(4, 3), dtype=np.float32
        )
        orig_data = arr.data.copy()
        orig_indices = arr.indices.copy()
        orig_indptr = arr.indptr.copy()
        expected = mg.minhash_many(arr.toarray())
        with np.errstate(divide="raise", invalid="raise"):
            actual = mg.minhash_many(arr)
        self.assertEqual(actual, expected)
        self.assertIsNone(actual[1])
        self.assertIsNone(actual[2])
        np.testing.assert_array_equal(arr.data, orig_data)
        np.testing.assert_array_equal(arr.indices, orig_indices)
        np.testing.assert_array_equal(arr.indptr, orig_indptr)

        # Narrow integer duplicate counts must not overflow or mutate input (including on older SciPy
        # where sparse.astype() sums duplicates in place before casting).
        for dtype, count in ((np.uint8, 128), (np.int8, 100)):
            weights = np.array([count, count], dtype=dtype)
            expected_narrow = mg.minhash_many(np.array([[0, 0, 2 * count], [0, 0, 0]], dtype=np.float32))
            for sparse_arr in (
                sp.sparse.coo_array((weights.copy(), ([0, 0], [2, 2])), shape=(2, 3)),
                sp.sparse.csr_array((weights.copy(), [2, 2], [0, 2, 2]), shape=(2, 3)),
            ):
                with self.subTest(dtype=dtype, kind=type(sparse_arr).__name__):
                    self.assertFalse(sparse_arr.has_canonical_format)
                    self.assertEqual(mg.minhash_many(sparse_arr), expected_narrow)
                    self.assertEqual(sparse_arr.dtype, dtype)
                    self.assertFalse(sparse_arr.has_canonical_format)
                    np.testing.assert_array_equal(sparse_arr.data, [count, count])

        # Sum duplicate float32 weights in COO order (matching minhash and COO.astype) so
        # int32 [2**24, 1, -(2**24)] at one coordinate is not lost during CSR conversion.
        cancel_vals = np.array([2**24, 1, -(2**24)], dtype=np.int32)
        expected_one = mg.minhash_many(np.array([[0, 1, 0]], dtype=np.float32))
        for cls in (sp.sparse.coo_matrix, sp.sparse.coo_array):
            with self.subTest(kind=cls.__name__):
                coo_cancel = cls((cancel_vals.copy(), ([0, 0, 0], [1, 1, 1])), shape=(1, 3))
                self.assertEqual(mg.minhash_many(coo_cancel), expected_one)
                self.assertEqual(coo_cancel.dtype, np.int32)
                np.testing.assert_array_equal(coo_cancel.data, cancel_vals)

        # Empty sparse arrays (0 rows or all zeros).
        for shape in ((0, 3), (2, 3)):
            with self.subTest(shape=shape):
                self.assertEqual(mg.minhash_many(sp.sparse.csr_array(shape, dtype=np.float32)), [None] * shape[0])

        # Sub-float32 negative weights and non-finite weights are rejected before narrowing.
        for bad_arr in (
            sp.sparse.csr_array(np.array([[1.0, -1e-50, 2.0]], dtype=np.float64)),
            sp.sparse.dok_array(np.array([[1.0, -1e-50, 2.0]], dtype=np.float64)),
            sp.sparse.coo_array(([1.0, -2e-50, 1e-50, 2.0], ([0] * 4, [0, 1, 1, 2])), shape=(1, 3)),
        ):
            with self.assertRaisesRegex(ValueError, "Input weights must be non-negative"):
                mg.minhash_many(bad_arr)

        cancelled = sp.sparse.coo_array(([1.0, -1e-50, 1e-50, 2.0], ([0] * 4, [0, 1, 1, 2])), shape=(1, 3))
        self.assertEqual(mg.minhash_many(cancelled), mg.minhash_many(np.array([[1.0, 0.0, 2.0]])))

        with self.assertRaisesRegex(ValueError, "Input weights must be finite"):
            mg.minhash_many(sp.sparse.csr_array(np.array([[1.0, np.nan, 2.0]], dtype=np.float64)))

        # Invalid rank, column count, and unsupported container types.
        # SciPy < 1.13 promotes 1D input in csr_array(...) to shape (1, n), so guard the 1D check.
        arr_1d = sp.sparse.csr_array(np.array([1.0, 0.0, 2.0], dtype=np.float32))
        if arr_1d.ndim == 1:
            with self.assertRaisesRegex(ValueError, "two dimensions"):
                mg.minhash_many(arr_1d)
        with self.assertRaisesRegex(ValueError, "Input dimension mismatch"):
            mg.minhash_many(sp.sparse.csr_array((1, 4), dtype=np.float32))
        with self.assertRaises(TypeError):
            mg.minhash_many([[1.0, 0.0, 2.0]])

    def test_minhash_dense_sparsity_paths_match_sparse_and_single_row(self):
        rng = np.random.RandomState(29)
        for dim, sample_size in ((1, 1), (17, 33), (200, 128), (500, 73)):
            mg = WeightedMinHashGenerator(dim, sample_size, seed=11)
            for zero_fraction in (0.0, 0.25, 0.5, 0.8, 0.95):
                v = rng.uniform(0.01, 50.0, size=dim).astype(np.float32)
                if zero_fraction > 0.0:
                    v[rng.uniform(size=dim) < zero_fraction] = 0.0
                    v[-1] = 2.5
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    dense_sketch = mg.minhash(v)
                    sparse_sketch = mg.minhash(sp.sparse.csr_matrix(v))
                self.assertEqual(dense_sketch, sparse_sketch)

        # Single nonzero entry in a high-dimensional dense vector.
        mg = WeightedMinHashGenerator(1000, 128, seed=5)
        one_hot = np.zeros(1000, dtype=np.float32)
        one_hot[777] = 3.25
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertEqual(mg.minhash(one_hot), mg.minhash(sp.sparse.csr_matrix(one_hot)))

    def test_minhash_many_strip_boundaries_match_minhash(self):
        mg = WeightedMinHashGenerator(60, 37, seed=13)
        rng = np.random.RandomState(19)
        # Mix empty rows, short rows, and rows longer than a single internal strip.
        X = np.zeros((10, 60), dtype=np.float32)
        X[1] = rng.uniform(0.1, 10.0, size=60)
        X[2] = 0.0
        X[2, [3, 19]] = [1.5, 2.5]
        X[4] = rng.uniform(0.1, 10.0, size=60)
        X[5] = rng.uniform(0.1, 10.0, size=60)
        X[7] = rng.uniform(0.1, 10.0, size=60)
        X[9] = rng.uniform(0.1, 10.0, size=60)
        expected = [mg.minhash(row) if row.any() else None for row in X]
        csr = sp.sparse.csr_matrix(X)
        # Force small _BATCH_VALUES so a single row straddles multiple internal strips.
        for batch_values in (37 * 8, 37 * 17, 37 * 45):
            with (
                self.subTest(batch_values=batch_values),
                patch("datasketch.weighted_minhash._BATCH_VALUES", batch_values),
            ):
                self.assertEqual(mg.minhash_many(csr), expected)
                self.assertEqual(mg.minhash_many(X), expected)

    def test_type_hints_resolve_with_and_without_sparray(self):
        for fn, param in (
            (_narrows_to_float32, "values"),
            (WeightedMinHashGenerator.minhash, "v"),
            (WeightedMinHashGenerator.minhash_many, "X"),
        ):
            with self.subTest(fn=fn.__qualname__):
                hints = typing.get_type_hints(fn)
                accepted = typing.get_args(hints[param])
                for candidate in (np.ndarray, sp.sparse.csr_matrix, sp.sparse.csr_array):
                    self.assertTrue(issubclass(candidate, accepted))
                if hasattr(sp.sparse, "sparray"):
                    self.assertIn(sp.sparse.sparray, accepted)


if __name__ == "__main__":
    unittest.main()

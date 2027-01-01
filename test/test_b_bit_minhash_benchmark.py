import unittest

from benchmark.sketches import b_bit_minhash_benchmark as benchmark


class TestMakeSets(unittest.TestCase):
    def test_union_size_and_exact_jaccard(self):
        for jaccard, union_size, expected in [
            (0.5, 10, 0.5),
            (0.5, 5, 0.4),
            (0.2, 5000, 0.2),
            (0.4, 5000, 0.4),
            (0.8, 5000, 0.8),
            (0.0, 7, 0.0),
            (1.0, 7, 1.0),
        ]:
            with self.subTest(jaccard=jaccard, union_size=union_size):
                a, b = benchmark.make_sets(jaccard, union_size)
                self.assertEqual(len(set(a)), len(a))
                self.assertEqual(len(set(b)), len(b))
                self.assertEqual(len(set(a) | set(b)), union_size)
                self.assertAlmostEqual(len(set(a) & set(b)) / union_size, expected)
                self.assertAlmostEqual(benchmark.exact_jaccard(a, b), expected)


class TestSketchSizes(unittest.TestCase):
    def test_serialized_and_array_bytes(self):
        # docs/b-bit-minhash.rst shows these numbers.
        self.assertEqual(
            benchmark.sketch_sizes(128, [1, 2, 3, 4]),
            {"lean": (528, 512), 1: (38, 512), 2: (54, 512), 3: (86, 512), 4: (86, 512)},
        )


if __name__ == "__main__":
    unittest.main()

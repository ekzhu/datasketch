import unittest
from unittest.mock import patch

try:
    from benchmark.sketches import minhash_gpu_benchmark as benchmark
except ModuleNotFoundError as exc:
    if exc.name != "matplotlib":
        raise
    raise unittest.SkipTest("Requires the benchmark extra") from exc


class TestBenchmark(unittest.TestCase):
    def test_unavailable_gpu(self):
        with patch("datasketch.minhash._gpu_available", return_value=False):
            for mode in ("disable", "detect"):
                self.assertIsNotNone(benchmark.bench_avg(10, 16, mode, 1, True))
            self.assertIsNone(benchmark.bench_avg(10, 16, "always", 1, True))

    def test_errors_propagate(self):
        for warmup in (False, True):
            with (
                self.subTest(warmup=warmup),
                patch.object(benchmark, "bench_once", side_effect=[RuntimeError("failed"), 1.0]),
                self.assertRaisesRegex(RuntimeError, "failed"),
            ):
                benchmark.bench_avg(10, 16, "disable", 1, warmup)

    def test_invalid_arguments(self):
        for flag in ("--sizes", "--num-perm", "--repeats", "--fixed-num-perm"):
            with self.subTest(flag=flag), patch("sys.argv", ["benchmark", flag, "-1"]), patch("sys.stderr"):
                with self.assertRaises(SystemExit) as error:
                    benchmark.main()
                self.assertEqual(error.exception.code, 2)

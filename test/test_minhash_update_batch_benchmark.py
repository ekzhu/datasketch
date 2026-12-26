from unittest.mock import patch

import pytest

from benchmark.sketches import minhash_update_batch_benchmark as benchmark


def test_reports_every_scheme(capsys):
    with patch("sys.argv", ["benchmark", "--tokens", "20", "--num-perm", "16", "--repeats", "2"]):
        benchmark.main()
    output = capsys.readouterr().out
    assert [output.count(scheme) for scheme in benchmark.SCHEMES] == [1, 1, 1]


@pytest.mark.parametrize("scheme", benchmark.SCHEMES)
def test_detects_different_results(scheme):
    with (
        patch.object(benchmark.MinHash, "update_batch"),
        pytest.raises(RuntimeError, match=f"differs from update for {scheme}"),
    ):
        benchmark.tokens_per_second([b"a", b"b"], scheme, 16, 1, 1)

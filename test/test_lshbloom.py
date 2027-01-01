import os
import tempfile
import unittest
from glob import glob

import numpy as np
import pytest

from datasketch.lsh_bloom import BloomTable, MinHashLSHBloom
from datasketch.minhash import MinHash

# pybloomfilter is an optional dependency (the `bloom` extra); the classes
# above import fine without it but raise on use. Skip rather than error when
# it is absent, as the GPU and storage-backend tests do for theirs -- but the
# `bloom` extra IS installed in CI (see .github/workflows/test.yml), so a
# missing pybloomfilter under CI means a broken setup, not an optional-dep
# absence: fail loudly there instead of silently dropping coverage.
try:
    import pybloomfilter  # noqa: F401

    BLOOM_AVAILABLE = True
except ImportError:
    if os.environ.get("CI"):
        raise
    BLOOM_AVAILABLE = False

_SKIP_REASON = "pybloomfilter not installed (pip install datasketch[bloom])"


@unittest.skipUnless(BLOOM_AVAILABLE, _SKIP_REASON)
class TestBloomTable(unittest.TestCase):
    def test_init_rejects_nonpositive_band_size(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            for band_size in (0, -1):
                fname = os.path.join(tmpdir, f"band-{band_size}.bf")
                with (
                    self.subTest(band_size=band_size),
                    self.assertRaisesRegex(ValueError, "band_size must be positive"),
                ):
                    BloomTable(10, 0.01, band_size=band_size, fname=fname)
                self.assertFalse(os.path.exists(fname))

    def test_insert(self):
        r = 3
        x = np.array([2, 3, 31], dtype=np.uint32)
        b = BloomTable(10, 0.01, band_size=r)
        b.insert(x)
        self.assertRaises(RuntimeError, b.insert, np.array([2, 2], dtype=np.uint32))

    def test_query(self):
        r = 3
        x = np.array([2, 3, 31], dtype=np.uint32)
        b = BloomTable(10, 0.01, band_size=r)
        b.insert(x)
        self.assertTrue(b.query(x))
        self.assertFalse(b.query(np.array([2, 3, 30], dtype=np.uint32)))
        self.assertRaises(RuntimeError, b.query, [2, 2])

    def test_query_distinguishes_bands_with_equal_sums(self):
        b = BloomTable(10, 1e-9, band_size=2)
        b.insert(np.array([1, 4], dtype=np.uint32))
        self.assertTrue(b.query(np.array([1, 4], dtype=np.uint32)))
        self.assertFalse(b.query(np.array([2, 3], dtype=np.uint32)))
        self.assertFalse(b.query(np.array([4, 1], dtype=np.uint32)))

    def test_band_hash_is_independent_of_dtype(self):
        b = BloomTable(10, 0.01, band_size=3)
        self.assertEqual(
            b._band_hash(np.array([2, 3, 31], dtype=np.uint32)),
            b._band_hash(np.array([2, 3, 31], dtype=np.uint64)),
        )

    def test_save(self):
        fname = "/tmp/bloomfilter.bf"  # noqa: S108
        if os.path.exists(fname):
            os.remove(fname)
        r = 3
        x = np.array([2, 3, 31], dtype=np.uint32)
        y = np.array([12, 10, 29], dtype=np.uint32)
        z = np.array([27, 30, 8], dtype=np.uint32)
        items = [x, y, z]
        b = BloomTable(10, 0.01, band_size=r, fname=fname)
        for item in items:
            b.insert(item)
        for item in items:
            self.assertTrue(b.query(item))
        b.sync()

        del b

        b_ = BloomTable(10, 0.01, band_size=r, fname=fname)
        for item in items:
            self.assertTrue(b_.query(item))


@unittest.skipUnless(BLOOM_AVAILABLE, _SKIP_REASON)
class TestMinHashLSHBloom(unittest.TestCase):
    def test_init(self):
        lsh = MinHashLSHBloom(threshold=0.8, n=10, fp=0.01)
        b1, r1 = lsh.b, lsh.r
        lsh = MinHashLSHBloom(threshold=0.8, weights=(0.2, 0.8), n=10, fp=0.01)
        b2, r2 = lsh.b, lsh.r
        self.assertTrue(b1 < b2)
        self.assertTrue(r1 > r2)
        self.assertTrue(len(lsh.hashtables) == lsh.b)

    def test_insert(self):
        lsh = MinHashLSHBloom(threshold=0.5, num_perm=16, n=10, fp=0.01)
        m1 = MinHash(16)
        m1.update(b"a")
        m2 = MinHash(16)
        m2.update(b"b")
        lsh.insert(m1)
        lsh.insert(m2)

        m3 = MinHash(18)
        self.assertRaises(ValueError, lsh.insert, m3)

    def test_query(self):
        lsh = MinHashLSHBloom(threshold=0.5, num_perm=16, n=10, fp=0.01)
        m1 = MinHash(16)
        m1.update(b"a")
        m2 = MinHash(16)
        m2.update(b"b")
        lsh.insert(m1)
        lsh.insert(m2)
        result = lsh.query(m1)
        self.assertTrue(result)
        result = lsh.query(m2)
        self.assertTrue(result)

        m3 = MinHash(18)
        self.assertRaises(ValueError, lsh.query, m3)

    def test_scheme_mismatch(self):
        lsh = MinHashLSHBloom(threshold=0.5, num_perm=16, n=10, fp=0.01)
        m1 = MinHash(16)
        m1.update(b"a")
        lsh.insert(m1)
        m2 = MinHash(16, scheme="legacy")
        m2.update(b"a")
        self.assertRaises(ValueError, lsh.insert, m2)
        self.assertRaises(ValueError, lsh.query, m2)

    def test_save(self):
        save_path = "./test_save/"
        for item in glob(f"{save_path}/*.bf"):
            os.remove(item)

        lsh = MinHashLSHBloom(threshold=0.5, num_perm=16, n=10, fp=0.01, save_dir=save_path)
        m1 = MinHash(16)
        m1.update(b"a")
        m2 = MinHash(16)
        m2.update(b"b")
        lsh.insert(m1)
        lsh.insert(m2)
        lsh.sync()

        lsh2 = MinHashLSHBloom(threshold=0.5, num_perm=16, n=10, fp=0.01, save_dir=save_path)
        result = lsh2.query(m1)
        self.assertTrue(result)
        result = lsh2.query(m2)
        self.assertTrue(result)

    def test_save_writes_format_marker_and_reloads(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            lsh = MinHashLSHBloom(threshold=0.5, num_perm=16, n=10, fp=0.01, save_dir=tmpdir)
            m1 = MinHash(16)
            m1.update(b"a")
            lsh.insert(m1)
            lsh.sync()
            self.assertTrue(os.path.exists(os.path.join(tmpdir, "format.json")))
            lsh2 = MinHashLSHBloom(threshold=0.5, num_perm=16, n=10, fp=0.01, save_dir=tmpdir)
            self.assertTrue(lsh2.query(m1))

    def test_load_rejects_directory_without_marker(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            lsh = MinHashLSHBloom(threshold=0.5, num_perm=16, n=10, fp=0.01, save_dir=tmpdir)
            lsh.sync()
            os.remove(os.path.join(tmpdir, "format.json"))
            with self.assertRaisesRegex(ValueError, "Rebuild the index"):
                MinHashLSHBloom(threshold=0.5, num_perm=16, n=10, fp=0.01, save_dir=tmpdir)

    def test_load_rejects_older_format_version(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            lsh = MinHashLSHBloom(threshold=0.5, num_perm=16, n=10, fp=0.01, save_dir=tmpdir)
            lsh.sync()
            with open(os.path.join(tmpdir, "format.json"), "w", encoding="utf-8") as f:
                f.write('{"format_version": 1}')
            with self.assertRaisesRegex(ValueError, "Rebuild the index"):
                MinHashLSHBloom(threshold=0.5, num_perm=16, n=10, fp=0.01, save_dir=tmpdir)

    def test_save_in_memory(self):
        with self.assertWarns(RuntimeWarning):
            lsh = MinHashLSHBloom(threshold=0.5, num_perm=16, n=10, fp=0.01, save_dir=None)

        m1 = MinHash(16)
        m1.update(b"a")
        m2 = MinHash(16)
        m2.update(b"b")
        lsh.insert(m1)
        lsh.insert(m2)

        with self.assertWarns(RuntimeWarning):
            lsh.sync()


@pytest.mark.parametrize("params", [(2, 0), (2, -1), (8, -1), (-2, -1)])
def test_minhash_lsh_bloom_init_rejects_nonpositive_rows(tmp_path, params):
    save_dir = tmp_path / "bloom"
    with pytest.raises(ValueError, match="rows"):
        MinHashLSHBloom(num_perm=16, n=10, fp=0.01, params=params, save_dir=str(save_dir))
    assert not save_dir.exists()


if __name__ == "__main__":
    unittest.main()


class _InMemoryBloomTable:
    def __init__(self, item_count, fp, band_size, fname=None):
        self.fname = fname
        if fname is not None:
            with open(fname, "wb") as f:
                f.write(b"")


def _listing(directory):
    return sorted(os.listdir(directory))


def test_old_format_directory_with_brackets_is_rejected_unmodified(tmp_path):
    old_dir = tmp_path / "index[1]"
    old_dir.mkdir()
    for i in range(3):
        (old_dir / f"band-{i}.bf").write_bytes(b"old")
    before = _listing(old_dir)
    with pytest.raises(ValueError, match="Rebuild the index"):
        MinHashLSHBloom(threshold=0.5, num_perm=16, n=10, fp=0.01, save_dir=str(old_dir))
    assert _listing(old_dir) == before
    assert not (old_dir / "format.json").exists()
    assert [p.read_bytes() for p in sorted(old_dir.glob("band-*.bf"))] == [b"old"] * 3


def test_new_directory_with_brackets_gets_marker(tmp_path, monkeypatch):
    import datasketch.lsh_bloom as lsh_bloom

    monkeypatch.setattr(lsh_bloom, "BloomTable", _InMemoryBloomTable)
    new_dir = tmp_path / "index[1]"
    MinHashLSHBloom(threshold=0.5, num_perm=16, n=10, fp=0.01, save_dir=str(new_dir))
    assert (new_dir / "format.json").exists()
    MinHashLSHBloom(threshold=0.5, num_perm=16, n=10, fp=0.01, save_dir=str(new_dir))


def test_failed_insert_does_not_poison_lshbloom_scheme():
    from unittest.mock import Mock, patch

    from datasketch.minhash import MinHash

    m_affine = MinHash(num_perm=16, scheme="affine32")
    m_affine.update(b"a")
    m_legacy = MinHash(num_perm=16, scheme="legacy")
    m_legacy.update(b"b")

    failing_table = Mock(insert=Mock(side_effect=RuntimeError("disk full")))
    with patch("datasketch.lsh_bloom.BloomTable", return_value=failing_table):
        lsh = MinHashLSHBloom(num_perm=16, params=(2, 4), n=10, fp=0.01, save_dir=None)
        with pytest.raises(RuntimeError, match="disk full"):
            lsh.insert(m_affine)
        assert lsh._minhash_scheme is None

    ok_table = Mock(insert=Mock(), query=Mock(return_value=True))
    with patch("datasketch.lsh_bloom.BloomTable", return_value=ok_table):
        lsh2 = MinHashLSHBloom(num_perm=16, params=(2, 4), n=10, fp=0.01, save_dir=None)
        lsh2.insert(m_legacy)
        assert lsh2._minhash_scheme == "legacy"


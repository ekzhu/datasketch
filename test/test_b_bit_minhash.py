import pickle
import struct

import numpy as np
import pytest

from datasketch import MinHash, bBitMinHash
from datasketch.minhash import _SCHEME_CODES, _SCHEME_LEGACY


def _reference_pack(bb: bBitMinHash) -> bytearray:
    """Reference scalar block-packing implementation matching pre-vectorization wire format."""
    slot_size, n, num_blocks, total = bb._bytesize()
    buf = bytearray(total)
    blocks = [0] * num_blocks
    for i in range(num_blocks):
        start = i * n
        for j, hv in enumerate(bb.hashvalues[start : start + n]):
            blocks[i] |= int(hv) << (n - 1 - j) * slot_size
    fmt = bb._params_fmt() + f"{num_blocks}Q"
    if bb.scheme == _SCHEME_LEGACY:
        struct.pack_into(fmt, buf, 0, bb.seed, bb.b, bb.r, bb.hashvalues.size, *blocks)
    else:
        struct.pack_into(fmt, buf, 0, bb.seed, bb.b, bb.r, -bb.hashvalues.size, _SCHEME_CODES[bb.scheme], *blocks)
    return buf


@pytest.mark.parametrize("scheme", ["affine32", "affine64", "legacy"])
@pytest.mark.parametrize("num_perm", [1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 63, 64, 65, 127, 128, 257])
def test_bbit_wire_format_byte_exact_and_roundtrip(scheme, num_perm):
    mh = MinHash(num_perm=num_perm, seed=42, scheme=scheme)
    mh.update_batch([f"tok-{i}".encode() for i in range(64)])

    for b in range(33):
        bb = bBitMinHash(mh, b=b, r=0.25)
        expected_bytes = _reference_pack(bb)
        actual_bytes = bb.__getstate__()
        assert actual_bytes == expected_bytes
        assert len(actual_bytes) == bb.bytesize()

        restored = pickle.loads(pickle.dumps(bb))
        assert restored == bb
        assert restored.hashvalues.dtype == np.uint32
        assert restored.hashvalues.flags.writeable

        # __setstate__ must also accept a memoryview directly.
        from_view = bBitMinHash.__new__(bBitMinHash)
        from_view.__setstate__(memoryview(expected_bytes))
        assert from_view == bb


@pytest.mark.parametrize("b", [0, 1, 2, 4, 8, 16, 32])
def test_bbit_legacy_empty_hashvalues_roundtrip(b):
    empty = bBitMinHash.__new__(bBitMinHash)
    empty.b = b
    empty.r = 0.0
    empty.seed = 7
    empty.scheme = _SCHEME_LEGACY
    empty.hashvalues = np.zeros((0,), dtype=np.uint32)

    buf = empty.__getstate__()
    assert buf == _reference_pack(empty)
    assert len(buf) == empty.bytesize()

    restored = pickle.loads(pickle.dumps(empty))
    assert restored == empty
    assert restored.hashvalues.shape == (0,)
    assert restored.hashvalues.dtype == np.uint32


def test_bbit_setstate_rejects_unknown_scheme_code():
    mh = MinHash(num_perm=16, seed=1, scheme="affine32")
    bb = bBitMinHash(mh, b=4)
    buf = bytearray(bb.__getstate__())
    # Corrupt the scheme code byte immediately after the <qBdi header.
    buf[struct.calcsize("<qBdi")] = 255
    restored = bBitMinHash.__new__(bBitMinHash)
    with pytest.raises(ValueError, match="Unknown permutation scheme code"):
        restored.__setstate__(buf)

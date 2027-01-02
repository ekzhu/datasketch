import pickle

import pytest

from datasketch.key_serialization import dumps_key, loads_key


@pytest.mark.parametrize(
    "key",
    [
        "",
        "hello",
        "résumé",
        "x" * 255,
        "x" * 256,
        "x" * 65536,
        b"",
        b"abc",
        b"y" * 255,
        b"y" * 256,
        b"y" * 65536,
        0,
        1,
        255,
        256,
        65535,
        65536,
        -1,
        -100000,
        2**63 - 1,
        -(2**63),
        2**80,
        -(2**80),
        2**2100,
        True,
        False,
        None,
        0.0,
        3.5,
        -1e100,
        (),
        (1,),
        (1, 2),
        (1, 2, 3),
        (1, 2, 3, 4),
        ("doc", 42),
        ("a", b"bytes", True, None, 3.5),
        ("x" * 300, b"y" * 300, -(2**80)),
        frozenset(),
        frozenset({"a", 1}),
        (("nested", 1), ("tuple", 2)),
    ],
)
def test_dumps_key_and_loads_key_roundtrip_all_protocols(key):
    encoded = dumps_key(key)
    assert loads_key(encoded) == key
    assert pickle.loads(encoded) == key
    has_bytes = isinstance(key, bytes) or (isinstance(key, tuple) and any(isinstance(x, bytes) for x in key))
    has_frozenset = isinstance(key, frozenset) or (
        isinstance(key, tuple) and any(isinstance(x, frozenset) for x in key)
    )
    for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
        if has_bytes and protocol < 3:
            continue
        if has_frozenset and protocol < 4:
            continue
        payload = pickle.dumps(key, protocol=protocol)
        assert loads_key(payload) == key


@pytest.mark.parametrize(
    "bad_payload",
    [
        b"",
        b".",
        b"\x80\x04",
        b"\x80\x04\x88",  # missing STOP
        b"\x80\x04\x8c\x05hello.\x8c\x01a.",  # trailing data
        b"\x80\x04\x8c\x05hello.extra",  # trailing garbage after STOP
        b"\x80\x04\x8c\x0aabc.",  # truncated SHORT_BINUNICODE
        b"\x80\x04\x8c\x02\xff\xfe.",  # invalid UTF-8 in SHORT_BINUNICODE
        b"\x80\x04X\x0a\x00\x00\x00abc.",  # truncated BINUNICODE
        b"\x80\x04X\x02\x00\x00\x00\xff\xfe.",  # invalid UTF-8 in BINUNICODE
        b"\x80\x04C\x05abc.",  # truncated SHORT_BINBYTES
        b"\x80\x04B\x05\x00\x00\x00abc.",  # truncated BINBYTES
        b"\x80\x04M\x01.",  # truncated BININT2
        b"\x80\x04J\x01\x02.",  # truncated BININT
        b"\x80\x04\x8a\x05\x01.",  # truncated LONG1
        b"\x80\x04\x8b\xff\xff\xff\xff.",  # negative LONG4 length
        b"\x80\x04G\x00\x00.",  # truncated BINFLOAT
        b"\x80\x04\x95\x05\x00\x00\x00\x00\x00\x00\x00K\x01.",  # mismatched FRAME size
        b"\x80\x04K",  # truncated BININT1
        b"\x80\x04(",  # empty MARK without TUPLE/STOP
        b"\x80\x04(K\x01K\x02tK\x03t.",  # double TUPLE with single MARK
        b"\x80\x04\x94K\x01.",  # MEMOIZE with empty stack
    ],
)
def test_loads_key_rejects_malformed_and_truncated_fast_path_inputs(bad_payload):
    with pytest.raises(pickle.UnpicklingError):
        loads_key(bad_payload)


@pytest.mark.parametrize(
    "forbidden_payload",
    [
        pickle.dumps(["list"]),
        pickle.dumps({"dict": 1}),
        pickle.dumps({"set"}),
        pickle.dumps(([],)),
        b"cposix\nsystem\n.",
        b"\x80\x04\x8c\x04eval\x94\x8c\x011\x94\x93.",  # STACK_GLOBAL + REDUCE
        b"\x80\x04Pfoo\n.",  # PERSID
    ],
)
def test_loads_key_rejects_forbidden_opcodes(forbidden_payload):
    with pytest.raises(pickle.UnpicklingError):
        loads_key(forbidden_payload)


def test_dumps_key_rejects_unsupported_and_subclass_types():
    class CustomStr(str):
        pass

    class CustomInt(int):
        pass

    for bad_key in ([1], {"a": 1}, CustomStr("x"), CustomInt(1), (CustomStr("x"),)):
        with pytest.raises(TypeError):
            dumps_key(bad_key)

    with pytest.raises(TypeError, match="hashable"):
        dumps_key(([],))

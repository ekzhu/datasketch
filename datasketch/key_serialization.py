"""Restricted serialization helpers for LSH keys stored in backends."""

from __future__ import annotations

import io
import pickle
import pickletools
import struct
from collections.abc import Hashable
from typing import Any

# Only data and framing used by the supported immutable built-ins. New
# pickle instructions must be reviewed before accepting them from storage.
_KEY_OPCODES = {
    "PROTO", "FRAME", "STOP", "MARK",
    "GET", "BINGET", "LONG_BINGET", "PUT", "BINPUT", "LONG_BINPUT", "MEMOIZE",
    "NONE", "NEWTRUE", "NEWFALSE", "INT", "BININT", "BININT1", "BININT2",
    "LONG", "LONG1", "LONG4", "FLOAT", "BINFLOAT",
    "UNICODE", "SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8",
    "SHORT_BINBYTES", "BINBYTES", "BINBYTES8",
    "EMPTY_TUPLE", "TUPLE", "TUPLE1", "TUPLE2", "TUPLE3", "FROZENSET",
}

_UNPACK_U16 = struct.Struct("<H").unpack_from
_UNPACK_I32 = struct.Struct("<i").unpack_from
_UNPACK_U32 = struct.Struct("<I").unpack_from
_UNPACK_U64 = struct.Struct("<Q").unpack_from
_UNPACK_F64 = struct.Struct(">d").unpack_from

_FAST_SCALAR_TYPES = (str, bytes, int, bool, type(None), float)
_FALLBACK = object()
_PICKLE_PROTO = pickle.HIGHEST_PROTOCOL


def _is_hashable(key: Any) -> bool:
    """Return whether ``key`` can actually be hashed.

    ``isinstance(key, Hashable)`` is insufficient for containers such as a
    tuple that contains a list: the tuple exposes ``__hash__`` but calling it
    still raises ``TypeError``.
    """
    if not isinstance(key, Hashable):
        return False
    try:
        hash(key)
    except TypeError:
        return False
    return True


def _is_trivially_safe_key(key: Any) -> bool:
    """Return True when ``key`` is an exact built-in primitive (or flat tuple of them).

    Exact built-in primitives (excluding subclasses, whose ``__reduce__`` could
    emit arbitrary globals) always hash cleanly and always serialize to safe
    primitive opcodes in ``_KEY_OPCODES``, avoiding a redundant ``loads_key``
    validation round-trip on every ``dumps_key`` call.
    """
    t = type(key)
    if t in _FAST_SCALAR_TYPES:
        return True
    if t is tuple:
        return all(type(item) in _FAST_SCALAR_TYPES for item in key)
    return False


def _try_loads_fast(payload: bytes) -> Any:
    """Strictly parse and decode unframed/single-frame protocol 4/5 primitive keys.

    Every byte in ``payload`` is validated against the restricted primitive
    subset (no globals, no persistent IDs, no mutable containers, no arbitrary
    memo indices, and no trailing bytes). Any payload outside this exact
    subset returns ``_FALLBACK`` so the full ``pickletools.genops`` +
    ``_RestrictedUnpickler`` path handles or rejects it.
    """
    end = len(payload)
    pos = 0
    proto = 0
    framed = False

    # Optional PROTO header (most payloads from dumps_key/pickle.dumps start with \x80\x04).
    if pos + 2 <= end and payload[0] == 0x80:
        proto = payload[1]
        if proto > _PICKLE_PROTO:
            return _FALLBACK
        pos = 2
        if pos + 9 <= end and payload[pos] == 0x95:
            frame_len = _UNPACK_U64(payload, pos + 1)[0]
            pos += 9
            if pos + frame_len != end:
                return _FALLBACK
            framed = True

    stack: list[Any] = []
    mark: int | None = None

    while pos < end:
        op = payload[pos]
        pos += 1

        if op == 0x8C:  # SHORT_BINUNICODE
            if pos >= end:
                return _FALLBACK
            n = payload[pos]
            pos += 1
            nxt = pos + n
            if nxt > end:
                return _FALLBACK
            try:
                stack.append(payload[pos:nxt].decode("utf-8"))
            except UnicodeDecodeError:
                return _FALLBACK
            pos = nxt
        elif op == 0x2E:  # STOP
            if pos != end or mark is not None or len(stack) != 1:
                return _FALLBACK
            key = stack[0]
            if type(key) in _FAST_SCALAR_TYPES:
                return key
            try:
                hash(key)
            except TypeError:
                return _FALLBACK
            return key
        elif op == 0x94:  # MEMOIZE
            if proto < 4 or not stack:
                return _FALLBACK
        elif op == 0x4B:  # BININT1
            if pos >= end:
                return _FALLBACK
            stack.append(payload[pos])
            pos += 1
        elif op == 0x43:  # SHORT_BINBYTES
            if pos >= end:
                return _FALLBACK
            n = payload[pos]
            pos += 1
            nxt = pos + n
            if nxt > end:
                return _FALLBACK
            stack.append(payload[pos:nxt])
            pos = nxt
        elif op == 0x42:  # BINBYTES
            if pos + 4 > end:
                return _FALLBACK
            n = _UNPACK_U32(payload, pos)[0]
            pos += 4
            nxt = pos + n
            if nxt > end:
                return _FALLBACK
            stack.append(payload[pos:nxt])
            pos = nxt
        elif op == 0x58:  # BINUNICODE
            if pos + 4 > end:
                return _FALLBACK
            n = _UNPACK_U32(payload, pos)[0]
            pos += 4
            nxt = pos + n
            if nxt > end:
                return _FALLBACK
            try:
                stack.append(payload[pos:nxt].decode("utf-8"))
            except UnicodeDecodeError:
                return _FALLBACK
            pos = nxt
        elif op == 0x4D:  # BININT2
            if pos + 2 > end:
                return _FALLBACK
            stack.append(_UNPACK_U16(payload, pos)[0])
            pos += 2
        elif op == 0x4A:  # BININT
            if pos + 4 > end:
                return _FALLBACK
            stack.append(_UNPACK_I32(payload, pos)[0])
            pos += 4
        elif op == 0x8A:  # LONG1
            if pos >= end:
                return _FALLBACK
            n = payload[pos]
            pos += 1
            nxt = pos + n
            if nxt > end:
                return _FALLBACK
            stack.append(int.from_bytes(payload[pos:nxt], "little", signed=True))
            pos = nxt
        elif op == 0x88:  # NEWTRUE
            stack.append(True)
        elif op == 0x89:  # NEWFALSE
            stack.append(False)
        elif op == 0x4E:  # NONE
            stack.append(None)
        elif op == 0x29:  # EMPTY_TUPLE
            stack.append(())
        elif op == 0x85:  # TUPLE1
            if not stack:
                return _FALLBACK
            stack[-1] = (stack[-1],)
        elif op == 0x86:  # TUPLE2
            if len(stack) < 2:
                return _FALLBACK
            a = stack.pop()
            stack[-1] = (stack[-1], a)
        elif op == 0x87:  # TUPLE3
            if len(stack) < 3:
                return _FALLBACK
            c = stack.pop()
            b = stack.pop()
            stack[-1] = (stack[-1], b, c)
        elif op == 0x28:  # MARK
            if mark is not None:
                return _FALLBACK
            mark = len(stack)
        elif op == 0x74:  # TUPLE
            if mark is None:
                return _FALLBACK
            items = tuple(stack[mark:])
            del stack[mark:]
            mark = None
            stack.append(items)
        elif op == 0x95:  # FRAME (only valid before first value when unframed)
            if framed or stack or mark is not None or proto < 4 or pos + 8 > end:
                return _FALLBACK
            frame_len = _UNPACK_U64(payload, pos)[0]
            pos += 8
            if pos + frame_len != end:
                return _FALLBACK
            framed = True
        elif op == 0x47:  # BINFLOAT
            if pos + 8 > end:
                return _FALLBACK
            stack.append(_UNPACK_F64(payload, pos)[0])
            pos += 8
        elif op == 0x8B:  # LONG4
            if pos + 4 > end:
                return _FALLBACK
            n = _UNPACK_I32(payload, pos)[0]
            pos += 4
            if n < 0 or pos + n > end:
                return _FALLBACK
            nxt = pos + n
            stack.append(int.from_bytes(payload[pos:nxt], "little", signed=True))
            pos = nxt
        elif op == 0x8E:  # BINBYTES8
            if proto < 4 or pos + 8 > end:
                return _FALLBACK
            n = _UNPACK_U64(payload, pos)[0]
            pos += 8
            nxt = pos + n
            if nxt > end:
                return _FALLBACK
            stack.append(payload[pos:nxt])
            pos = nxt
        elif op == 0x8D:  # BINUNICODE8
            if proto < 4 or pos + 8 > end:
                return _FALLBACK
            n = _UNPACK_U64(payload, pos)[0]
            pos += 8
            nxt = pos + n
            if nxt > end:
                return _FALLBACK
            try:
                stack.append(payload[pos:nxt].decode("utf-8"))
            except UnicodeDecodeError:
                return _FALLBACK
            pos = nxt
        else:
            return _FALLBACK

    return _FALLBACK


class _RestrictedUnpickler(pickle.Unpickler):
    """Unpickler that forbids importing every global callable and class."""

    def find_class(self, module: str, name: str) -> Any:
        global_name = f"{module}.{name}"
        raise pickle.UnpicklingError(f"global {global_name!r} is forbidden in an LSH key")

    def persistent_load(self, pid: Any) -> Any:
        raise pickle.UnpicklingError("persistent IDs are forbidden in an LSH key")


def _try_loads_direct(payload: bytes) -> Any:
    """O(1) direct decoder for the most common protocol-4 single-primitive payloads."""
    n = len(payload)
    if n >= 16 and payload[:3] == b"\x80\x04\x95":
        op = payload[11]
        if op == 0x8C and payload[-2:] == b"\x94.":  # FRAME + SHORT_BINUNICODE + MEMOIZE + STOP
            slen = payload[12]
            if n == 15 + slen and _UNPACK_U64(payload, 3)[0] == 4 + slen:
                try:
                    return payload[13:-2].decode("utf-8")
                except UnicodeDecodeError:
                    return _FALLBACK
        elif op == 0x43 and payload[-2:] == b"\x94.":  # FRAME + SHORT_BINBYTES + MEMOIZE + STOP
            slen = payload[12]
            if n == 15 + slen and _UNPACK_U64(payload, 3)[0] == 4 + slen:
                return payload[13:-2]
        elif n >= 19 and payload[-2:] == b"\x94.":
            if op == 0x58:  # FRAME + BINUNICODE + MEMOIZE + STOP
                slen = _UNPACK_U32(payload, 12)[0]
                if n == 19 + slen and _UNPACK_U64(payload, 3)[0] == 8 + slen:
                    try:
                        return payload[16:-2].decode("utf-8")
                    except UnicodeDecodeError:
                        return _FALLBACK
            elif op == 0x42:  # FRAME + BINBYTES + MEMOIZE + STOP
                slen = _UNPACK_U32(payload, 12)[0]
                if n == 19 + slen and _UNPACK_U64(payload, 3)[0] == 8 + slen:
                    return payload[16:-2]
    elif n >= 4 and payload[:2] == b"\x80\x04" and payload[-1] == 0x2E:
        if n == 7 and payload[2] == 0x4B:  # BININT1
            return payload[3]
        if n == 8 and payload[2] == 0x4D:  # BININT2
            return _UNPACK_U16(payload, 3)[0]
        if n == 10 and payload[2] == 0x4A:  # BININT
            return _UNPACK_I32(payload, 3)[0]
        if n == 4:
            op = payload[2]
            if op == 0x88:
                return True
            if op == 0x89:
                return False
            if op == 0x4E:
                return None
            if op == 0x29:
                return ()
    return _FALLBACK


def loads_key(payload: bytes) -> Hashable:
    """Load a backend key without allowing global object construction."""
    if not isinstance(payload, bytes):
        raise pickle.UnpicklingError("expected bytes for a serialized LSH key")
    fast = _try_loads_direct(payload)
    if fast is not _FALLBACK:
        return fast
    fast = _try_loads_fast(payload)
    if fast is not _FALLBACK:
        return fast
    try:
        for opcode, argument, position in pickletools.genops(payload):
            if opcode.name not in _KEY_OPCODES:
                raise pickle.UnpicklingError(f"opcode {opcode.name!r} is forbidden in an LSH key")
            if opcode.name == "STOP" and position != len(payload) - 1:
                raise pickle.UnpicklingError("trailing data in serialized LSH key")
            if opcode.name in {"PUT", "BINPUT", "LONG_BINPUT"} and (
                not isinstance(argument, int) or not 0 <= argument < len(payload)
            ):
                raise pickle.UnpicklingError("invalid memo index in serialized LSH key")
        key = _RestrictedUnpickler(io.BytesIO(payload)).load()
    except (EOFError, AttributeError, TypeError, ValueError, OverflowError) as error:
        raise pickle.UnpicklingError("invalid serialized LSH key") from error
    if not _is_hashable(key):
        raise pickle.UnpicklingError("serialized LSH key is not hashable")
    return key


def dumps_key(key: Hashable) -> bytes:
    """Serialize a key and ensure the restricted loader can read it back."""
    if _is_trivially_safe_key(key):
        return pickle.dumps(key)
    if not _is_hashable(key):
        raise TypeError("LSH keys must be hashable")
    t = type(key)
    try:
        payload = pickle.dumps(key)
        loads_key(payload)
    except (pickle.PickleError, AttributeError, TypeError) as error:
        if t in (tuple, frozenset):
            detail = f"the {t.__name__} contains an unsupported member"
        else:
            detail = f"unsupported key type {t.__name__!r}"
        raise TypeError(
            f"prepickle=True supports keys made from primitive built-in types only; {detail}"
        ) from error
    return payload

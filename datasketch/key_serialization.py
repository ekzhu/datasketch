"""Restricted serialization helpers for LSH keys stored in backends."""

from __future__ import annotations

import io
import pickle
import pickletools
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


class _RestrictedUnpickler(pickle.Unpickler):
    """Unpickler that forbids importing every global callable and class."""

    def find_class(self, module: str, name: str) -> Any:
        global_name = f"{module}.{name}"
        raise pickle.UnpicklingError(f"global {global_name!r} is forbidden in an LSH key")

    def persistent_load(self, pid: Any) -> Any:
        raise pickle.UnpicklingError("persistent IDs are forbidden in an LSH key")


def loads_key(payload: bytes) -> Hashable:
    """Load a backend key without allowing global object construction."""
    if not isinstance(payload, bytes):
        raise pickle.UnpicklingError("expected bytes for a serialized LSH key")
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
    if not _is_hashable(key):
        raise TypeError("LSH keys must be hashable")
    try:
        payload = pickle.dumps(key)
        loads_key(payload)
    except (pickle.PickleError, AttributeError, TypeError) as error:
        if type(key) in (tuple, frozenset):
            detail = f"the {type(key).__name__} contains an unsupported member"
        else:
            detail = f"unsupported key type {type(key).__name__!r}"
        raise TypeError(
            f"prepickle=True supports keys made from primitive built-in types only; {detail}"
        ) from error
    return payload

from __future__ import annotations

import copy
import struct
import warnings
from collections.abc import Iterable
from itertools import chain
from numbers import Integral
from typing import Callable, Optional

import numpy as np

try:
    from .hyperloglog_const import _bias, _raw_estimate, _thresholds
except ImportError:
    # For Python 2
    from hyperloglog_const import _bias, _raw_estimate, _thresholds

from datasketch.hashfunc import sha1_hash32, sha1_hash64

# Get the number of bits starting from the first non-zero bit to the right
_bit_length = lambda bits: bits.bit_length()
# For < Python 2.7
if not hasattr(int, "bit_length"):
    _bit_length = lambda bits: len(bin(bits)) - 2 if bits > 0 else 0


class HyperLogLog:
    """The HyperLogLog data sketch for estimating
    cardinality of very large dataset in a single pass.
    The original HyperLogLog is described `here
    <http://algo.inria.fr/flajolet/Publications/FlFuGaMe07.pdf>`_.

    This HyperLogLog implementation is based on:
    https://github.com/svpcom/hyperloglog

    Args:
        p (int): The precision parameter. It is ignored if
            the `reg` is given.
        reg (Optional[numpy.ndarray]): The internal state.
            This argument is for initializing the HyperLogLog from
            an existing one.
        hashfunc (Callable): The hash function used by this MinHash.
            It takes the input passed to the `update` method and
            returns an unsigned integer that can be encoded with 32 bits.
            The default hash function is based on SHA1 from hashlib_.
            Pickling keeps a custom hash function, so it must be picklable
            itself, for example a module-level function rather than a lambda.
        hashobj (**deprecated**): This argument is deprecated since version
            1.4.0. It is a no-op and has been replaced by `hashfunc`.

    """

    __slots__ = ("alpha", "hashfunc", "m", "max_rank", "p", "reg")

    # The range of the hash values used for HyperLogLog
    _hash_range_bit = 32
    _hash_range_byte = 4
    _default_hashfunc = staticmethod(sha1_hash32)

    def _get_alpha(self, p):
        if not (4 <= p <= 16):
            raise ValueError("p=%d should be in range [4 : 16]" % p)
        if p == 4:
            return 0.673
        if p == 5:
            return 0.697
        if p == 6:
            return 0.709
        return 0.7213 / (1.0 + 1.079 / (1 << int(p)))

    def __init__(
        self,
        p: int = 8,
        reg: Optional[np.ndarray] = None,
        hashfunc: Callable = sha1_hash32,
        hashobj: Optional[object] = None,  # Deprecated
    ):
        if reg is None:
            if isinstance(p, bool) or not isinstance(p, Integral):
                raise ValueError("p must be an integer in range [4 : 16]")
            self.p = int(p)
            alpha = self._get_alpha(self.p)
            self.m = 1 << self.p
        else:
            # Check if the register has the correct type
            if not isinstance(reg, np.ndarray):
                raise ValueError("The imported register must be a numpy.ndarray.")
            if reg.ndim != 1:
                raise ValueError("The imported register must be a 1-dimensional array.")
            # We have to check if the imported register has the correct length.
            self.m = reg.size
            if self.m == 0:
                raise ValueError("The imported register has incorrect size. Expect a power of 2.")
            self.p = _bit_length(self.m) - 1
            if 1 << self.p != self.m:
                raise ValueError("The imported register has incorrect size. Expect a power of 2.")
            alpha = self._get_alpha(self.p)
        # Check the hash function.
        if not callable(hashfunc):
            raise ValueError("The hashfunc must be a callable.")
        # Check for use of hashobj and issue warning.
        if hashobj is not None:
            warnings.warn("hashobj is deprecated, use hashfunc instead.", DeprecationWarning, stacklevel=2)
        if reg is None:
            self.reg = np.zeros((self.m,), dtype=np.int8)
        else:
            # Generally we trust the user to import register that contains
            # reasonable counter values, so we don't check for every values.
            self.reg = reg
        self.hashfunc = hashfunc
        # Common settings
        self.alpha = alpha
        self.max_rank = self._hash_range_bit - self.p

    def update(self, b) -> None:
        """Update the HyperLogLog with a new data value in bytes.
        The value will be hashed using the hash function specified by
        the `hashfunc` argument in the constructor.

        Args:
            b: The value to be hashed using the hash function specified.

        Example:
            To update with a new string value (using the default SHA1 hash
            function, which requires bytes as input):

            .. code-block:: python

                hll = HyperLogLog()
                hll.update("new value".encode("utf-8"))

            We can also use a different hash function, for example, `pyfarmhash`:

            .. code-block:: python

                import farmhash


                def _hash_32(b):
                    return farmhash.hash32(b)


                hll = HyperLogLog(hashfunc=_hash_32)
                hll.update("new value")

        """
        # Digest the hash object to get the hash value
        hv = self.hashfunc(b)
        # Get the index of the register using the first p bits of the hash
        reg_index = hv & (self.m - 1)
        # Get the rest of the hash
        bits = hv >> self.p
        # Update the register without redundant array writes on non-improving hashes.
        if bits < 0:
            raise ValueError(
                "hashfunc returned a negative value, expecting an unsigned %d-bit integer. "
                "Some hash functions are signed by default." % self._hash_range_bit
            )
        rank = self.max_rank - bits.bit_length() + 1
        if rank <= 0:
            raise ValueError(
                "Hash value overflow, maximum size is %d\
                    bits"
                % self.max_rank
            )
        reg = self.reg
        if rank > reg[reg_index]:
            reg[reg_index] = rank

    def update_batch(self, b: Iterable) -> None:
        """Update the HyperLogLog with new data values.
        The values will be hashed using the hash function specified by
        the `hashfunc` argument in the constructor.

        Args:
            b (Iterable): Values to be hashed using the hash function specified.

        Example:
            To update with an iterable of byte strings (using the default SHA1
            hash function, which requires bytes as input):

            .. code-block:: python

                hll = HyperLogLog()
                hll.update_batch([s.encode("utf-8") for s in ["value1", "value2"]])

        """
        values = iter(b)
        try:
            first = next(values)
        except StopIteration:
            return

        hashfunc = self.hashfunc
        mask = self.m - 1
        p = self.p
        get_rank = self._get_rank
        # Stage register updates in a fixed-size O(m) Python list so a
        # mid-stream hash or rank-overflow error leaves self.reg unchanged.
        reg = self.reg.tolist()
        for value in chain((first,), values):
            hv = hashfunc(value)
            reg_index = hv & mask
            rank = get_rank(hv >> p)
            if rank > reg[reg_index]:
                reg[reg_index] = rank
        self.reg[:] = reg

    @staticmethod
    def _sum_inv_pow2(reg: np.ndarray) -> float:
        """Compute sum(2.0 ** (-reg)) accurately using exponent shifts when safe."""
        if reg.size == 0:
            return 0.0
        if reg.dtype == np.int8:
            if int(reg.min()) >= 0:
                return float(np.ldexp(1.0, -reg.astype(np.int32)).sum())
        elif reg.dtype.kind in "iu" and int(reg.min()) >= 0 and int(reg.max()) <= 1022:
            return float(np.ldexp(1.0, -reg.astype(np.int32)).sum())
        # Cast before negation so unsigned imported registers do not wrap.
        return float(np.sum(2.0 ** (-reg.astype(np.float64))))

    def count(self) -> float:
        """Estimate the cardinality of the data values seen so far.

        Returns:
            float: The estimated cardinality.

        """
        e = self.alpha * float(self.m**2) / self._sum_inv_pow2(self.reg)
        # Small range correction
        small_range_threshold = (5.0 / 2.0) * self.m
        if abs(e - small_range_threshold) / small_range_threshold < 0.15:
            warnings.warn(
                "Warning: estimate is close to error correction threshold. "
                "Output may not satisfy HyperLogLog accuracy guarantee.",
                stacklevel=2,
            )
        if e <= small_range_threshold:
            num_zero = self.m - np.count_nonzero(self.reg)
            # Linear counting is only defined when at least one register is zero;
            # otherwise the raw estimate is used (Flajolet et al., 2007, Figure 3).
            if num_zero > 0:
                return self._linearcounting(num_zero)
        # Normal range, no correction
        if e <= (1.0 / 30.0) * (1 << 32):
            return e
        # Large range correction
        return self._largerange_correction(e)

    def merge(self, other: HyperLogLog) -> None:
        """Merge the other HyperLogLog with this one, making this the union of the
        two.

        Args:
            other (HyperLogLog): The other HyperLogLog to be merged.

        Raises:
            ValueError: If the two have different precisions or hash widths.

        """
        if self.m != other.m or self.p != other.p:
            raise ValueError(
                "Cannot merge HyperLogLog with different\
                    precisions."
            )
        if self._hash_range_bit != other._hash_range_bit:
            raise ValueError("Cannot merge HyperLogLog with different hash widths")
        if self.reg.dtype == other.reg.dtype and self.reg.flags.writeable:
            np.maximum(self.reg, other.reg, out=self.reg)
        else:
            self.reg = np.maximum(self.reg, other.reg)

    def digest(self) -> np.ndarray:
        """Returns:
        numpy.array: The current internal state.

        """
        return copy.copy(self.reg)

    def copy(self) -> HyperLogLog:
        """Create a copy of the current HyperLogLog by exporting its state.

        Returns:
            HyperLogLog: A copy of the current HyperLogLog.

        """
        return self.__class__(reg=self.digest(), hashfunc=self.hashfunc)

    def is_empty(self) -> bool:
        """Returns:
        bool: True if the current HyperLogLog is empty - at the state of just
        initialized.

        """
        return not bool(self.reg.any())

    def clear(self) -> None:
        """Reset the current HyperLogLog to empty."""
        self.reg = np.zeros((self.m,), dtype=np.int8)

    def __len__(self) -> int:
        """Returns:
        int: Get the size of the HyperLogLog as the size of
            `reg`.

        """
        return len(self.reg)

    def __eq__(self, other: HyperLogLog) -> bool:
        """Check equivalence between two HyperLogLogs.

        Args:
            other (HyperLogLog):

        Returns:
            bool: True if both have the same internal state.

        """
        return (
            type(self) is type(other)
            and self.p == other.p
            and self.m == other.m
            and np.array_equal(self.reg, other.reg)
        )

    def _get_rank(self, bits):
        if bits < 0:
            # The bit length ignores the sign, so signed hash values never look
            # like they have their top bit set: ranks of 1 are missing, and the
            # estimate comes out twice as large.
            raise ValueError(
                "hashfunc returned a negative value, expecting an unsigned %d-bit integer. "
                "Some hash functions are signed by default." % self._hash_range_bit
            )
        rank = self.max_rank - _bit_length(bits) + 1
        if rank <= 0:
            raise ValueError(
                "Hash value overflow, maximum size is %d\
                    bits"
                % self.max_rank
            )
        return rank

    def _linearcounting(self, num_zero):
        return self.m * np.log(self.m / float(num_zero))

    def _largerange_correction(self, e):
        return -(1 << 32) * np.log(1.0 - e / (1 << 32))

    @classmethod
    def union(cls, *hyperloglogs: HyperLogLog) -> HyperLogLog:
        if len(hyperloglogs) < 2:
            raise ValueError(
                "Cannot union less than 2 HyperLogLog\
                    sketches"
            )
        m = hyperloglogs[0].m
        if not all(h.m == m for h in hyperloglogs):
            raise ValueError(
                "Cannot union HyperLogLog sketches with\
                    different precisions"
            )
        if not all(h._hash_range_bit == cls._hash_range_bit for h in hyperloglogs):
            raise ValueError("Cannot union HyperLogLog sketches with different hash widths")
        # Reduce sketches in place instead of stacking all register arrays into
        # an O(N * m) dense matrix.
        reg = hyperloglogs[0].reg.copy()
        if all(h.reg.dtype == reg.dtype for h in hyperloglogs[1:]):
            for h in hyperloglogs[1:]:
                np.maximum(reg, h.reg, out=reg)
        else:
            for h in hyperloglogs[1:]:
                reg = np.maximum(reg, h.reg)
        return cls(reg=reg, hashfunc=hyperloglogs[0].hashfunc)

    _BYTE_SIZE = struct.calcsize("B")

    def bytesize(self) -> int:
        """Get the size of the HyperLogLog in bytes."""
        # Since p is no larger than 64, use 8 bits for p and 8 bits per register.
        # TODO: is there a way to use 5 bits instead of 8 bits
        # to store integer in Python?
        return self._BYTE_SIZE * (1 + self.m)

    def serialize(self, buf):
        m = self.m
        view = memoryview(buf).cast("B")
        if view.nbytes < self._BYTE_SIZE * (1 + m):
            raise ValueError(
                "The buffer does not have enough space\
                    for holding this HyperLogLog."
            )
        reg = self.reg
        if reg.dtype == np.int8 and reg.flags.c_contiguous:
            if reg.size and int(reg.min()) < 0:
                raise ValueError("Register values must be in range [0, 127] for serialization")
            view[0] = self.p
            view[1 : 1 + m] = reg.view(np.uint8).data
        else:
            registers = reg.astype(np.uint8)
            if np.any(registers > 127) or not np.array_equal(registers, reg):
                raise ValueError("Register values must be in range [0, 127] for serialization")
            view[0] = self.p
            view[1 : 1 + m] = np.ascontiguousarray(registers).data

    @classmethod
    def _as_byte_view(cls, buf):
        if isinstance(buf, memoryview) and buf.format == "B" and buf.ndim == 1 and buf.c_contiguous:
            return buf
        return memoryview(buf).cast("B")

    @classmethod
    def _read_registers(cls, buf, m: int) -> np.ndarray:
        """Read the m registers that follow the precision in a serialized sketch."""
        view = cls._as_byte_view(buf)
        if view.nbytes < cls._BYTE_SIZE + m:
            raise struct.error(f"unpack_from requires a buffer of at least {cls._BYTE_SIZE + m} bytes")
        # Copy into a fresh writable array because bytes/memoryview sources may be read-only.
        registers = np.empty(m, dtype=np.int8)
        registers[:] = view[cls._BYTE_SIZE : cls._BYTE_SIZE + m]
        if registers.size and int(registers.min()) < 0:
            raise ValueError("The buffer has register values out of range [0, 127]")
        return registers

    @classmethod
    def deserialize(cls, buf):
        view = cls._as_byte_view(buf)
        if view.nbytes < cls._BYTE_SIZE:
            raise struct.error("unpack_from requires a buffer of at least 1 bytes")
        p = view[0]
        if cls in (HyperLogLog, HyperLogLogPlusPlus):
            h = cls.__new__(cls)
            h.p = p
            alpha = h._get_alpha(p)
            h.m = 1 << p
            h.reg = cls._read_registers(view, h.m)
            h.hashfunc = h._default_hashfunc
            h.alpha = alpha
            h.max_rank = h._hash_range_bit - p
            return h
        h = cls(p)
        h.reg = cls._read_registers(view, h.m)
        return h

    def __getstate__(self):
        buf = bytearray(self._BYTE_SIZE * (1 + self.m))
        self.serialize(buf)
        # A sketch with the default hash function keeps the buffer-only
        # state, so earlier versions can still read it.
        if self.hashfunc is self._default_hashfunc:
            return buf
        return (buf, self.hashfunc)

    def __setstate__(self, state):
        # State written by earlier versions, or for the default hash
        # function, is the buffer alone.
        if isinstance(state, tuple):
            buf, hashfunc = state
        else:
            buf, hashfunc = state, self._default_hashfunc
        view = self._as_byte_view(buf)
        if view.nbytes < self._BYTE_SIZE:
            raise struct.error("unpack_from requires a buffer of at least 1 bytes")
        p = view[0]
        if not callable(hashfunc):
            raise ValueError("The hashfunc must be a callable.")
        self.p = p
        alpha = self._get_alpha(p)
        self.m = 1 << p
        self.reg = self._read_registers(view, self.m)
        self.hashfunc = hashfunc
        self.alpha = alpha
        self.max_rank = self._hash_range_bit - p


class HyperLogLogPlusPlus(HyperLogLog):
    """HyperLogLog++ is an enhanced HyperLogLog `from Google.

    <http://research.google.com/pubs/pub40671.html>`_.
    Main changes from the original HyperLogLog:

    1. Use 64 bits instead of 32 bits for hash function
    2. A new small-cardinality estimation scheme
    3. Sparse representation (not implemented here)

    Args:
        p (int): The precision parameter. It is ignored if
            the `reg` is given.
        reg (Optional[numpy.array]): The internal state.
            This argument is for initializing the HyperLogLog from
            an existing one.
        hashfunc (Callable): The hash function used by this MinHash.
            It takes the input passed to the `update` method and
            returns an unsigned integer that can be encoded with 64 bits.
            The default hash function is based on SHA1 from hashlib_.
            Pickling keeps a custom hash function, so it must be picklable
            itself, for example a module-level function rather than a lambda.
        hashobj (**deprecated**): This argument is deprecated since version
            1.4.0. It is a no-op and has been replaced by `hashfunc`.

    """

    _hash_range_bit = 64
    _hash_range_byte = 8
    _default_hashfunc = staticmethod(sha1_hash64)

    def __init__(
        self,
        p: int = 8,
        reg: Optional[np.ndarray] = None,
        hashfunc: Callable = sha1_hash64,
        hashobj: Optional[object] = None,
    ):
        super(HyperLogLogPlusPlus, self).__init__(p=p, reg=reg, hashfunc=hashfunc, hashobj=hashobj)

    def _get_threshold(self, p):
        return _thresholds[p - 4]

    _ORIG_BIAS = _bias
    _ORIG_RAW_ESTIMATE = _raw_estimate
    _SORTED_BIAS_TABLES: Optional[list[tuple[list[float], list[tuple[float, float, int]]]]] = None
    _BISECT_LEFT: Optional[Callable] = None

    @classmethod
    def _ensure_bias_tables(cls) -> None:
        global _BISECT_LEFT
        if cls._SORTED_BIAS_TABLES is not None:
            return
        from bisect import bisect_left

        tables = []
        for est_arr, bias_arr in zip(cls._ORIG_RAW_ESTIMATE, cls._ORIG_BIAS):
            order = np.argsort(est_arr, kind="mergesort")
            vals = est_arr[order].tolist()
            entries = [(float(est_arr[i]), float(bias_arr[i]), int(i)) for i in order]
            tables.append((vals, entries))
        cls._BISECT_LEFT = bisect_left
        cls._SORTED_BIAS_TABLES = tables

    def _estimate_bias(self, e, p):
        if _bias is self._ORIG_BIAS and _raw_estimate is self._ORIG_RAW_ESTIMATE and 4 <= p <= 18:
            if self._SORTED_BIAS_TABLES is None:
                self._ensure_bias_tables()
            tables = self._SORTED_BIAS_TABLES
            bisect_left = self._BISECT_LEFT
            if tables is not None and bisect_left is not None:
                vals, entries = tables[p - 4]
                n = len(vals)
                pos = bisect_left(vals, e)
                left = pos - 1
                right = pos
                chosen = []
                for _ in range(6):
                    if left < 0:
                        chosen.append(entries[right])
                        right += 1
                    elif right >= n:
                        chosen.append(entries[left])
                        left -= 1
                    else:
                        dl = e - vals[left]
                        dr = vals[right] - e
                        if dl < dr or (dl == dr and entries[left][2] < entries[right][2]):
                            chosen.append(entries[left])
                            left -= 1
                        else:
                            chosen.append(entries[right])
                            right += 1
                return sum(item[1] for item in chosen) / 6.0
        bias_vector = _bias[p - 4]
        estimate_vector = _raw_estimate[p - 4]
        nearest_neighbors = np.argsort((e - estimate_vector) ** 2)[:6]
        return np.mean(bias_vector[nearest_neighbors])

    def count(self) -> float:
        """Estimate the cardinality of the data values seen so far."""
        num_zero = self.m - np.count_nonzero(self.reg)
        if num_zero > 0:
            # linear counting
            lc = self._linearcounting(num_zero)
            if lc <= self._get_threshold(self.p):
                return lc
        e = self.alpha * float(self.m**2) / self._sum_inv_pow2(self.reg)
        if e <= 5 * self.m:
            return e - self._estimate_bias(e, self.p)
        return e

from __future__ import annotations

import copy
import hashlib
import struct
import warnings
from collections.abc import Iterable
from itertools import islice
from numbers import Integral
from typing import Callable, Optional

import numpy as np

try:
    from .hyperloglog_const import _bias, _raw_estimate, _thresholds
except ImportError:
    # For Python 2
    from hyperloglog_const import _bias, _raw_estimate, _thresholds

from datasketch.hashfunc import sha1_hash32, sha1_hash64

# Zero-copy views over the leading 4 or 8 bytes of each 20-byte SHA-1 digest.
_SHA1_DT32 = np.dtype([("h", "<u4"), ("pad", "V16")])
_SHA1_DT64 = np.dtype([("h", "<u8"), ("pad", "V12")])
_TINY_BATCH_THRESHOLD = 64
_SCATTER_AT_THRESHOLD = 256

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
        # Update the register
        self.reg[reg_index] = max(self.reg[reg_index], self._get_rank(bits))

    def _hashes_to_uint(self, raw_hvs: list, width: int, u_type, max_val: int) -> np.ndarray:
        arr = np.asarray(raw_hvs)
        kind = arr.dtype.kind
        if kind == "b":
            return arr.astype(u_type)
        if kind == "f" or arr.dtype == object:
            # NumPy promotes mixed-magnitude Python ints (e.g. 0 and 2**63) to
            # float64 and values >= 2**64 to object; convert integer sequences
            # via explicit integer dtype while rejecting floats and non-integers.
            for hv in raw_hvs:
                if isinstance(hv, (int, np.integer)) and not isinstance(hv, bool):
                    if hv < 0:
                        raise ValueError(
                            "hashfunc returned a negative value, expecting an unsigned %d-bit integer. "
                            "Some hash functions are signed by default." % width
                        )
                    if hv >= max_val:
                        raise ValueError(
                            "Hash value overflow, maximum size is %d\
                                bits"
                            % self.max_rank
                        )
                else:
                    _ = hv & 1
            return np.array(raw_hvs, dtype=np.uint64)
        if kind not in "iu":
            # Let bitwise AND raise TypeError for strings and other unsupported types.
            _ = arr & 1
        if kind == "i":
            if int(arr.min()) < 0:
                raise ValueError(
                    "hashfunc returned a negative value, expecting an unsigned %d-bit integer. "
                    "Some hash functions are signed by default." % width
                )
            if width == 32:
                if int(arr.max()) >= max_val:
                    raise ValueError(
                        "Hash value overflow, maximum size is %d\
                            bits"
                        % self.max_rank
                    )
                return arr.astype(np.uint32)
            return arr.view(np.uint64)
        if width == 32 and int(arr.max()) >= max_val:
            raise ValueError(
                "Hash value overflow, maximum size is %d\
                    bits"
                % self.max_rank
            )
        return arr if arr.dtype == u_type else arr.astype(u_type)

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
        first_chunk = list(islice(values, _TINY_BATCH_THRESHOLD))
        if not first_chunk:
            return

        hashfunc = self.hashfunc
        p = self.p
        mask_int = self.m - 1
        max_rank = self.max_rank
        width = self._hash_range_bit

        if len(first_chunk) < _TINY_BATCH_THRESHOLD:
            # Stage tiny batches in an O(m) Python list to avoid NumPy dispatch
            # overhead while keeping self.reg unchanged on mid-stream errors.
            reg = self.reg.tolist()
            for value in first_chunk:
                hv = hashfunc(value)
                reg_index = hv & mask_int
                rank = self._get_rank(hv >> p)
                if rank > reg[reg_index]:
                    reg[reg_index] = rank
            self.reg[:] = reg
            return

        chunk_size = 8192 if self.m <= 16384 else 16384
        staged = self.reg.copy()
        u_type = np.uint32 if width == 32 else np.uint64
        mask_u = u_type(mask_int)
        shift_u = u_type(p)
        direct_frexp = width == 32 or p >= 11
        is_default_sha1 = (hashfunc is sha1_hash32 and width == 32) or (hashfunc is sha1_hash64 and width == 64)
        sha1 = hashlib.sha1
        sha1_dt = _SHA1_DT32 if width == 32 else _SHA1_DT64
        max_val = 1 << width

        batch = first_chunk
        while batch:
            if is_default_sha1:
                raw = b"".join([sha1(value).digest() for value in batch])
                hvs = np.frombuffer(raw, dtype=sha1_dt)["h"]
            else:
                hvs = self._hashes_to_uint([hashfunc(value) for value in batch], width, u_type, max_val)

            reg_idx = hvs & mask_u
            shifted = hvs >> shift_u
            if direct_frexp:
                # For width == 32 or (width == 64 and p >= 11), shifted < 2**53
                # so frexp's exponent equals bit_length(shifted) exactly.
                _, exp = np.frexp(shifted)
            else:
                hi = shifted >> np.uint64(32)
                _, exp_hi = np.frexp(hi)
                _, exp_lo = np.frexp(shifted & np.uint64(0xFFFFFFFF))
                exp = np.where(hi, exp_hi + 32, exp_lo)
            ranks = max_rank - exp + 1

            n = len(hvs)
            if n <= _SCATTER_AT_THRESHOLD:
                np.maximum.at(staged, reg_idx, ranks)
            else:
                order = np.argsort(reg_idx, kind="quicksort")
                s_idx = reg_idx[order]
                s_rk = ranks[order]
                diff = np.empty(n, dtype=bool)
                diff[0] = True
                diff[1:] = s_idx[1:] != s_idx[:-1]
                starts = np.flatnonzero(diff)
                u_starts = s_idx[starts]
                staged[u_starts] = np.maximum(staged[u_starts], np.maximum.reduceat(s_rk, starts))

            batch = list(islice(values, chunk_size))

        self.reg[:] = staged

    def count(self) -> float:
        """Estimate the cardinality of the data values seen so far.

        Returns:
            float: The estimated cardinality.

        """
        # Cast before negation so unsigned imported registers do not wrap.
        e = self.alpha * float(self.m**2) / np.sum(2.0 ** (-self.reg.astype(np.float64)))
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
        return not np.any(self.reg)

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
        reg = np.maximum.reduce([h.reg for h in hyperloglogs])
        return cls(reg=reg, hashfunc=hyperloglogs[0].hashfunc)

    def bytesize(self) -> int:
        """Get the size of the HyperLogLog in bytes."""
        # Since p is no larger than 64, use 8 bits
        p_size = struct.calcsize("B")
        # Each register value is no larger than 64, use 8 bits
        # TODO: is there a way to use 5 bits instead of 8 bits
        # to store integer in Python?
        reg_val_size = struct.calcsize("B")
        return p_size + reg_val_size * self.m

    def serialize(self, buf):
        if memoryview(buf).nbytes < self.bytesize():
            raise ValueError(
                "The buffer does not have enough space\
                    for holding this HyperLogLog."
            )
        registers = self.reg.astype(np.uint8)
        if np.any(registers > 127) or not np.array_equal(registers, self.reg):
            raise ValueError("Register values must be in range [0, 127] for serialization")
        # Copy the registers as one block. Format "B" would first turn each of
        # them into a Python integer.
        struct.pack_into("B%ds" % self.m, buf, 0, self.p, registers.tobytes())

    @staticmethod
    def _read_registers(buf, m: int) -> np.ndarray:
        """Read the m registers that follow the precision in a serialized sketch."""
        fmt, offset = "%ds" % m, struct.calcsize("B")
        try:
            data = struct.unpack_from(fmt, buf, offset)[0]
        except TypeError:
            data = struct.unpack_from(fmt, memoryview(buf), offset)[0]
        # Copy, because an array on top of a bytes object is read-only.
        registers = np.frombuffer(data, dtype=np.int8).copy()
        if np.any(registers < 0):
            raise ValueError("The buffer has register values out of range [0, 127]")
        return registers

    @classmethod
    def deserialize(cls, buf):
        try:
            p = struct.unpack_from("B", buf, 0)[0]
        except TypeError:
            p = struct.unpack_from("B", memoryview(buf), 0)[0]
        h = cls(p)
        h.reg = cls._read_registers(buf, h.m)
        return h

    def __getstate__(self):
        buf = bytearray(self.bytesize())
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
        try:
            p = struct.unpack_from("B", buf, 0)[0]
        except TypeError:
            p = struct.unpack_from("B", memoryview(buf), 0)[0]
        self.__init__(p=p, hashfunc=hashfunc)
        self.reg = self._read_registers(buf, self.m)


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

    def _estimate_bias(self, e, p):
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
        # Cast before negation so unsigned imported registers do not wrap.
        e = self.alpha * float(self.m**2) / np.sum(2.0 ** (-self.reg.astype(np.float64)))
        if e <= 5 * self.m:
            return e - self._estimate_bias(e, self.p)
        return e

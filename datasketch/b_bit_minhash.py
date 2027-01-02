"""Implements the b-bit MinHash.
http://research.microsoft.com/pubs/120078/wfc0398-liPS.pdf.

b-bit MinHash reduces storage space by storing only the b lowest bits
of each minimum hashed value, without significant loss of accuracy.
"""

import math
import struct

import numpy as np

from datasketch.minhash import _SCHEME_CODES, _SCHEME_CODES_INV, _SCHEME_LEGACY, _VALID_SCHEMES


class bBitMinHash:
    """b-bit MinHash of an existing :class:`datasketch.MinHash`.

    b-bit MinHash reduces storage by keeping only the lowest `b` bits of
    each minimum hash value, at some loss of accuracy. It supports
    :meth:`jaccard` and pickle serialization, but cannot be updated with
    new values and cannot be used with the LSH indexes. See `b-Bit Minwise
    Hashing <http://research.microsoft.com/pubs/120078/wfc0398-liPS.pdf>`_
    by Ping Li and Arnd Christian König.

    Args:
        minhash (datasketch.MinHash): The MinHash to compress.
        b (int): The number of lowest bits to keep for each minimum hash
            value, between 0 and 32.
        r (float): The expected ratio of set size to the size of the
            universe of all values, used by the Jaccard estimator. Leave
            at 0.0 if unknown: the estimator then uses the limit as the
            ratio goes to zero.

    """

    __slots__ = ("b", "hashvalues", "r", "scheme", "seed")

    # seed as int64
    # b as uint8
    # r as float64
    # num_perm as int32 (negated and followed by a scheme code byte for
    # non-legacy permutation schemes; legacy payloads predate the field)
    _serial_fmt_params = "<qBdi"
    # each block as uint64
    _serial_fmt_block = "Q"

    def __init__(self, minhash, b=1, r=0.0):
        """Initialize a b-bit MinHash given an existing full MinHash
        object and parameter b - the number of bits to store for
        each minimum hashed values in the MinHash object.
        """
        b = int(b)
        r = float(r)
        if b > 32 or b < 0:
            raise ValueError("b must be an integer in [0, 32]")
        if not 0.0 <= r <= 1.0:
            raise ValueError("r must be a float in [0.0, 1.0]")
        bmask = (1 << b) - 1
        self.hashvalues = np.bitwise_and(minhash.hashvalues, bmask).astype(np.uint32)
        self.seed = minhash.seed
        # Requiring the attribute (rather than assuming a default) keeps a
        # sketch type without a scheme from being silently mislabeled.
        self.scheme = minhash.scheme
        if self.scheme not in _VALID_SCHEMES:
            raise ValueError("scheme must be one of %s, got %r" % (", ".join(_VALID_SCHEMES), self.scheme))
        self.b = b
        self.r = r

    def __eq__(self, other):
        """Check for full equality of two b-bit MinHash objects."""
        return (
            type(self) is type(other)
            and self.scheme == other.scheme
            and self.seed == other.seed
            and self.b == other.b
            and self.r == other.r
            and np.array_equal(self.hashvalues, other.hashvalues)
        )

    def jaccard(self, other):
        """Estimate the Jaccard similarity (resemblance) between this b-bit
        MinHash and the other.

        Args:
            other (bBitMinHash): The other b-bit MinHash.

        Returns:
            float: The estimated Jaccard similarity.

        Raises:
            ValueError: If the two b-bit MinHashes have different b values,
                different permutation schemes, different seeds, or
                different numbers of permutation functions.

        """
        if self.b != other.b:
            raise ValueError(
                "Cannot compare two b-bit MinHashes with different b values"
            )
        if self.scheme != other.scheme:
            raise ValueError(
                "Cannot compare two b-bit MinHashes with different permutation schemes"
            )
        if self.seed != other.seed:
            raise ValueError(
                "Cannot compare two b-bit MinHashes with different set of permutations"
            )
        if self.hashvalues.size != other.hashvalues.size:
            raise ValueError(
                "Cannot compare two b-bit MinHashes with different numbers of permutations"
            )
        intersection = np.count_nonzero(self.hashvalues == other.hashvalues)
        raw_est = float(intersection) / float(self.hashvalues.size)
        a1 = self._calc_a(self.r, self.b)
        a2 = self._calc_a(other.r, other.b)
        c1, c2 = self._calc_c(a1, a2, self.r, other.r)
        return (raw_est - c1) / (1 - c2)

    def bytesize(self):
        """Get the serialized size of this b-bit MinHash in number of bytes."""
        return self._bytesize()[-1]

    def _params_fmt(self):
        """The struct format of the parameter header for this scheme."""
        if self.scheme == _SCHEME_LEGACY:
            return self._serial_fmt_params
        # Non-legacy schemes append a scheme code byte to the parameters.
        return self._serial_fmt_params + "B"

    def __getstate__(self):
        """Called when pickling the b-bit MinHash object.
        Returns a bytearray which will then be pickled.
        """
        slot_size, n, num_blocks, total = self._bytesize()
        buffer = bytearray(total)
        size = self.hashvalues.size
        if self.scheme == _SCHEME_LEGACY:
            header_size = struct.calcsize(self._serial_fmt_params)
            struct.pack_into(self._serial_fmt_params, buffer, 0, self.seed, self.b, self.r, size)
        else:
            # A negated size marks the post-2.0.0 format carrying a scheme code.
            header_size = struct.calcsize(self._serial_fmt_params) + 1
            struct.pack_into(
                self._serial_fmt_params + "B",
                buffer,
                0,
                self.seed,
                self.b,
                self.r,
                -size,
                _SCHEME_CODES[self.scheme],
            )
        if num_blocks == 0:
            return buffer
        hv = self.hashvalues
        rem = size % n
        dst = memoryview(buffer)[header_size:]
        if slot_size == 1:
            if rem:
                padded = np.zeros(num_blocks * 64, dtype=np.uint8)
                padded[:size] = hv
            else:
                padded = hv.astype(np.uint8, copy=False)
            packed = np.packbits(padded, bitorder="big")
            dst[:] = packed.view(">u8").astype("<u8").view(np.uint8)
        elif slot_size == 2:
            if rem:
                padded = np.zeros(num_blocks * 32, dtype=np.uint8)
                padded[:size] = hv
            else:
                padded = hv.astype(np.uint8, copy=False)
            pairs = padded.reshape(-1, 2)
            quads_in = pairs[:, 0] << 2
            quads_in |= pairs[:, 1]
            quads = quads_in.reshape(-1, 2)
            packed = quads[:, 0] << 4
            packed |= quads[:, 1]
            dst[:] = packed.view(">u8").astype("<u8").view(np.uint8)
        elif slot_size == 4:
            if rem:
                padded = np.zeros(num_blocks * 16, dtype=np.uint8)
                padded[:size] = hv
            else:
                padded = hv.astype(np.uint8, copy=False)
            pairs = padded.reshape(-1, 2)
            packed = pairs[:, 0] << 4
            packed |= pairs[:, 1]
            dst[:] = packed.view(">u8").astype("<u8").view(np.uint8)
        elif slot_size == 8:
            if rem:
                padded = np.zeros(num_blocks * 8, dtype=np.uint8)
                padded[:size] = hv
                dst[:] = padded.view(">u8").astype("<u8").view(np.uint8)
            else:
                dst[:] = hv.astype(np.uint8, copy=False).view(">u8").astype("<u8").view(np.uint8)
        elif slot_size == 16:
            if rem:
                padded = np.zeros(num_blocks * 4, dtype=">u2")
                padded[:size] = hv
                dst[:] = padded.view(">u8").astype("<u8").view(np.uint8)
            else:
                dst[:] = hv.astype(">u2", copy=False).view(">u8").astype("<u8").view(np.uint8)
        else:
            if rem:
                padded = np.zeros(num_blocks * 2, dtype=">u4")
                padded[:size] = hv
                dst[:] = padded.view(">u8").astype("<u8").view(np.uint8)
            else:
                dst[:] = hv.astype(">u4", copy=False).view(">u8").astype("<u8").view(np.uint8)
        return buffer

    def __setstate__(self, buf):
        """Called when unpickling the b-bit MinHash object.
        Initialize the object with data in the buffer.
        """
        try:
            self.seed, self.b, self.r, num_perm = struct.unpack_from(self._serial_fmt_params, buf, 0)
        except TypeError:
            buf = memoryview(buf)
            self.seed, self.b, self.r, num_perm = struct.unpack_from(self._serial_fmt_params, buf, 0)
        offset = struct.calcsize(self._serial_fmt_params)
        if num_perm >= 0:
            # Payloads from before version 2.0.0 have no scheme field.
            self.scheme = _SCHEME_LEGACY
        else:
            num_perm = -num_perm
            (scheme_code,) = struct.unpack_from("<B", buf, offset)
            if scheme_code not in _SCHEME_CODES_INV:
                raise ValueError("Unknown permutation scheme code: %d" % scheme_code)
            self.scheme = _SCHEME_CODES_INV[scheme_code]
            offset += 1
        slot_size = self._find_slot_size(self.b)
        n = 64 // slot_size
        num_blocks = (num_perm + n - 1) // n
        if num_blocks == 0:
            self.hashvalues = np.zeros((0,), dtype=np.uint32)
            return
        # Swap each 8-byte little-endian block into a native uint64 so byte 0
        # holds the earliest hash values in the block across all slot widths.
        blocks = np.frombuffer(buf, dtype=">u8", count=num_blocks, offset=offset).astype(np.uint64)
        if slot_size == 1:
            self.hashvalues = np.unpackbits(blocks.view(np.uint8), bitorder="big")[:num_perm].astype(np.uint32)
        elif slot_size == 2:
            raw = blocks.view(np.uint8)
            pairs = np.empty((raw.size, 2), dtype=np.uint8)
            pairs[:, 0] = raw >> 4
            pairs[:, 1] = raw & 0x0F
            flat_pairs = pairs.ravel()
            out = np.empty((flat_pairs.size, 2), dtype=np.uint8)
            out[:, 0] = flat_pairs >> 2
            out[:, 1] = flat_pairs & 0x03
            self.hashvalues = out.ravel()[:num_perm].astype(np.uint32)
        elif slot_size == 4:
            raw = blocks.view(np.uint8)
            out = np.empty((raw.size, 2), dtype=np.uint8)
            out[:, 0] = raw >> 4
            out[:, 1] = raw & 0x0F
            self.hashvalues = out.ravel()[:num_perm].astype(np.uint32)
        elif slot_size == 8:
            self.hashvalues = blocks.view(np.uint8)[:num_perm].astype(np.uint32)
        elif slot_size == 16:
            self.hashvalues = blocks.view(">u2")[:num_perm].astype(np.uint32)
        else:
            self.hashvalues = blocks.view(">u4")[:num_perm].astype(np.uint32)

    def _calc_a(self, r, b):
        """Compute the function A(r, b)."""
        if r == 0.0:
            # Find the limit of A(r, b) as r -> 0.
            return 1.0 / (1 << b)
        if r == 1.0:
            # log(1 - r) is undefined, and A(1, b) = 0^(2^b - 1).
            return 0.0 ** (2**b - 1)
        # Work with log(1 - r): for a small r, 1 - r rounds to 1 and the
        # denominator 1 - (1 - r)^(2^b) would lose its digits or become 0.
        log_q = math.log1p(-r)
        return r * math.exp((2**b - 1) * log_q) / -math.expm1(2**b * log_q)

    def _calc_c(self, a1, a2, r1, r2):
        """Compute the functions C1 and C2."""
        if r1 == 0.0 and r2 == 0.0:
            # Find the limits of C1 and C2 as r1 -> 0 and r2 -> 0
            # Since the b-value must be the same and r1 = r2,
            # we have A1(r1, b1) = A2(r2, b2) = A,
            # then the limits for both C1 and C2 are A.
            return a1, a2
        # Normalize the weights before using them: 1 / (r1 + r2) overflows
        # when both ratios are subnormal.
        w1 = r1 / (r1 + r2)
        w2 = r2 / (r1 + r2)
        c1 = a1 * w2 + a2 * w1
        c2 = a1 * w1 + a2 * w2
        return c1, c2

    def _find_slot_size(self, b):
        if b == 1:
            return 1
        if b == 2:
            return 2
        if b <= 4:
            return 4
        if b <= 8:
            return 8
        if b <= 16:
            return 16
        if b <= 32:
            return 32
        raise ValueError("Incorrect value of b")

    def _bytesize(self):
        # Get the size of the slot for storing one b-bit hashed value
        slot_size = self._find_slot_size(self.b)
        # Get the number of slots to be stored in each 64-bit block
        num_slots_per_block = 64 // slot_size
        # Get the number of blocks required
        num_blocks = (self.hashvalues.size + num_slots_per_block - 1) // num_slots_per_block
        # Get the total serialized size
        total = struct.calcsize(self._params_fmt() + "%d%s" % (num_blocks, self._serial_fmt_block))
        return slot_size, num_slots_per_block, num_blocks, total

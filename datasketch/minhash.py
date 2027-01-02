from __future__ import annotations

import copy
import warnings
from collections.abc import Generator, Iterable
from itertools import chain, islice
from typing import TYPE_CHECKING, Callable, Optional, Union

try:
    from typing import Literal  # py3.8+; if older, you can fallback to typing_extensions
except ImportError:
    from typing_extensions import Literal

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

# GPU backend
try:
    import cupy as cp
except ImportError:
    cp = None

from datasketch.hashfunc import sha1_hash32, sha1_hash64

# The size of a hash value in number of bytes
hashvalue_byte_size = len(bytes(np.int64(42).data))

# http://en.wikipedia.org/wiki/Mersenne_prime
_mersenne_prime = np.uint64((1 << 61) - 1)
_max_hash = np.uint64((1 << 32) - 1)
_hash_range = 1 << 32

# Target size of one CPU permutation matrix, excluding NumPy temporaries.
_CPU_BLOCK_BYTES = 4 * 1024 * 1024
# The same for a GPU, where larger blocks save transfers.
_GPU_BLOCK_BYTES = 256 * 1024 * 1024

# Permutation schemes.
#
# "affine32" / "affine64" (since 2.0.0): the input hash is pre-mixed once with
# the MurmurHash3 finalizer (a fixed bijection), then each permutation applies
# phv_k = a_k * h + b_k computed in uint{w}, where the hardware wraparound IS
# the modulo 2^w. With a_k odd the map is a bijection on [0, 2^w), so the
# permutation step cannot introduce hash collisions -- unlike "legacy", whose
# fold from the 61-bit prime range down to 32 bits behaves like a random
# function and inflates similarity estimates on large sets.
# See https://github.com/ekzhu/datasketch/issues/212.
#
# a_k * h + b_k mod 2^w is 2-universal but not provably min-wise independent,
# so the estimator's accuracy here is empirical, not proven: it rests on the
# bijection property (which removes the large-set collision bias above), the
# fmix pre-mix (which spreads structured inputs), and the bias/accuracy
# benchmarks in benchmark/sketches/ and test/test_minhash_schemes.py.
#
# "legacy" (the only scheme before 2.0.0): (a * h + b) % mersenne_prime
# truncated to 32 bits, stored in uint64. Preserved bit-for-bit so sketches
# created by earlier versions keep working.
_SCHEME_LEGACY = "legacy"
_SCHEME_AFFINE32 = "affine32"
_SCHEME_AFFINE64 = "affine64"
_VALID_SCHEMES = (_SCHEME_AFFINE32, _SCHEME_AFFINE64, _SCHEME_LEGACY)

# Per-scheme storage dtype and maximum hash value (also the "empty" sentinel).
_SCHEME_DTYPES = {
    _SCHEME_LEGACY: np.uint64,
    _SCHEME_AFFINE32: np.uint32,
    _SCHEME_AFFINE64: np.uint64,
}
_SCHEME_MAX_HASHES = {
    _SCHEME_LEGACY: _max_hash,
    _SCHEME_AFFINE32: np.uint32((1 << 32) - 1),
    _SCHEME_AFFINE64: np.uint64((1 << 64) - 1),
}
_SCHEME_WIDTHS = {
    _SCHEME_AFFINE32: 32,
    _SCHEME_AFFINE64: 64,
}

# Scheme codes used in the LeanMinHash and bBitMinHash byte formats. Legacy
# payloads have no scheme field (they predate it), so there is no code for
# the legacy scheme.
_SCHEME_CODES = {
    _SCHEME_AFFINE32: 1,
    _SCHEME_AFFINE64: 2,
}
_SCHEME_CODES_INV = {code: scheme for scheme, code in _SCHEME_CODES.items()}

# MurmurHash3 finalizer constants per width:
# (shift1, multiplier1, shift2, multiplier2, shift3).
_FMIX_CONSTANTS = {
    32: (np.uint32(16), np.uint32(0x85EBCA6B), np.uint32(13), np.uint32(0xC2B2AE35), np.uint32(16)),
    64: (np.uint64(33), np.uint64(0xFF51AFD7ED558CCD), np.uint64(33), np.uint64(0xC4CEB9FE1A85EC53), np.uint64(33)),
}


def _fmix(hv, width: int):
    """Apply the MurmurHash3 finalizer, a fixed avalanching bijection on
    [0, 2^width).

    Used as a one-shot pre-mix so that structured or weakly hashed inputs
    (e.g. sequential integers with an identity hash function) are safe to
    feed to the affine permutations. Operates element-wise on numpy or cupy
    unsigned integer arrays; multiplication wraps around, which is the
    intended modulo 2^width arithmetic.

    """
    s1, m1, s2, m2, s3 = _FMIX_CONSTANTS[width]
    hv = hv ^ (hv >> s1)
    hv = hv * m1
    hv = hv ^ (hv >> s2)
    hv = hv * m2
    return hv ^ (hv >> s3)


def _check_scheme_consistency(known: Optional[str], minhash) -> Optional[str]:
    """Check the permutation scheme of a MinHash given to an LSH index
    against the scheme of the MinHash previously given to it, and return
    the scheme the index should remember.

    Hash values carry no trace of the scheme that produced them, so mixing
    schemes in one index silently returns wrong results instead of failing;
    this check makes it fail. Sketch types without a scheme attribute
    (WeightedMinHash) are exempt.
    """
    scheme = getattr(minhash, "scheme", None)
    if scheme is None:
        return known
    if known is None:
        return scheme
    if scheme != known:
        raise ValueError(
            "MinHash scheme %r does not match scheme %r of the MinHash previously given to this index" % (scheme, known)
        )
    return known


def _generate_permutations(seed, num_perm: int, scheme: str) -> np.ndarray:
    gen = np.random.RandomState(seed)
    if scheme == _SCHEME_LEGACY:
        # Create parameters for a random bijective permutation function
        # that maps a 32-bit hash value to another 32-bit hash value.
        # http://en.wikipedia.org/wiki/Universal_hashing
        return np.array(
            [
                (
                    gen.randint(1, _mersenne_prime, dtype=np.uint64),
                    gen.randint(0, _mersenne_prime, dtype=np.uint64),
                )
                for _ in range(num_perm)
            ],
            dtype=np.uint64,
        ).T
    # Affine permutations h -> a * h + b mod 2^width. An odd `a` makes the
    # map bijective: a collision requires 2^width to divide a * (h1 - h2),
    # and an odd `a` contributes no factors of two. (An even `a` would
    # collapse the value range instead.)
    width = _SCHEME_WIDTHS[scheme]
    dtype = _SCHEME_DTYPES[scheme]
    a = gen.randint(0, 1 << (width - 1), num_perm, dtype=dtype) * dtype(2) + dtype(1)
    b = gen.randint(0, 1 << width, num_perm, dtype=dtype)
    return np.array([a, b])


# Seeding a generator takes longer than hashing a short document, and most programs
# create all their MinHashes with the same seed and number of permutations.
# A dict and not `lru_cache`, which cloudpickle cannot send by value.
_MAX_CACHED_NUM_PERM = 4096
_MAX_CACHED_PERMUTATIONS = 16
_permutations_cache: dict[tuple[int, int, str], np.ndarray] = {}


_GPU_OK_CACHE: Optional[bool] = None


def _gpu_available() -> bool:
    global _GPU_OK_CACHE
    if cp is None:
        return False
    if _GPU_OK_CACHE is not None:
        return _GPU_OK_CACHE
    try:
        _GPU_OK_CACHE = cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        _GPU_OK_CACHE = False
    return _GPU_OK_CACHE


class MinHash:
    """MinHash is a probabilistic data structure for computing
    `Jaccard similarity`_ between sets.

    Args:
        num_perm (int): Number of random permutation functions.
            It will be ignored if `hashvalues` is not None.
        seed (int): The random seed controls the set of random
            permutation functions generated for this MinHash.
        gpu_mode : {'disable', 'detect', 'always'}, default 'disable'
            Controls GPU use in :meth:`update_batch`.

            - ``'disable'`` — always CPU.
            - ``'detect'`` — use GPU if available, otherwise CPU.
            - ``'always'`` — require GPU; raise ``RuntimeError`` if CuPy/CUDA
            is unavailable.
        hashfunc (Optional[Callable]): The hash function used by
            this MinHash.
            It takes the input passed to the :meth:`update` method and
            returns an integer that can be encoded with 32 bits for the
            "affine32" and "legacy" schemes, or with 64 bits for the
            "affine64" scheme.
            If None (default), a SHA1-based hash function matching the
            scheme width is used (:func:`datasketch.hashfunc.sha1_hash32`
            or :func:`datasketch.hashfunc.sha1_hash64`).
            Users can use `farmhash` for better performance.
            See the example in :meth:`update`.
        hashobj (**deprecated**): This argument is deprecated since version
            1.4.0. It is a no-op and has been replaced by `hashfunc`.
        hashvalues (Optional[Iterable]): The hash values is
            the internal state of the MinHash. It can be specified for faster
            initialization using the existing :attr:`hashvalues` of another
            MinHash. `scheme` must then be specified explicitly, because hash
            values carry no trace of the scheme that produced them.
        permutations (Optional[Tuple[Iterable, Iterable]]): The permutation
            function parameters as a tuple of two lists. This argument
            can be specified for faster initialization using the existing
            :attr:`permutations` from another MinHash. `scheme` must then be
            specified explicitly.
        scheme (Optional[str]): The permutation scheme: one of ``"affine32"``,
            ``"affine64"``, and ``"legacy"``. If None (the default), the
            scheme is ``"affine32"``; however, when `hashvalues` or
            `permutations` are given, the scheme of the MinHash they came
            from must be passed explicitly (``"legacy"`` for values created
            by datasketch before 2.0.0).

            - ``"affine32"`` — the input hash is pre-mixed once with the
              32-bit MurmurHash3 finalizer, then permuted with
              ``a * h + b mod 2^32`` (``a`` odd, a bijection). Hash values
              are stored as uint32, halving memory use compared to
              ``"legacy"``, and the permutation step is collision-free.
            - ``"affine64"`` — same construction over 64-bit hash values,
              for very large sets (roughly 100 million elements or more)
              where any 32-bit input hash saturates and inflates similarity
              estimates regardless of the permutation scheme.
            - ``"legacy"`` — the scheme used before version 2.0.0, kept for
              compatibility with existing serialized sketches. It is biased
              on large sets and slower; do not use it for new data.

            MinHash created with different schemes cannot be compared,
            merged, or unioned.

    Note:
        Hashing and permutation *generation* always run on CPU to preserve
        existing semantics; only the permutation application and the
        columnwise min-reduction inside :meth:`update_batch` may run on GPU.

    Note:
        To save memory usage, consider using :class:`datasketch.LeanMinHash`.

    Note:
        Since version 1.1.1, MinHash will only support serialization using
        pickle_. ``serialize`` and ``deserialize`` methods are removed,
        and are supported in :class:`datasketch.LeanMinHash` instead.
        MinHash serialized before version 1.1.1 cannot be deserialized properly
        in newer versions (`need to migrate? <https://github.com/ekzhu/datasketch/issues/18>`_).

    Note:
        Since version 1.1.3, MinHash uses Numpy's random number generator
        instead of Python's built-in random package. This change makes the
        hash values consistent across different Python versions.
        The side-effect is that now MinHash created before version 1.1.3 won't
        work (i.e., :meth:`jaccard`, :meth:`merge` and :meth:`union`)
        with those created after.

    Note:
        Since version 2.0.0, the default permutation scheme is ``"affine32"``,
        which produces different hash values than earlier versions. MinHash
        pickled by earlier versions deserializes with ``scheme="legacy"`` and
        keeps working, but new MinHash interoperates with it only when
        created with ``scheme="legacy"`` explicitly. Any persisted LSH index
        must be rebuilt with sketches of a single scheme.

    .. _`Jaccard similarity`: https://en.wikipedia.org/wiki/Jaccard_index
    .. _hashlib: https://docs.python.org/3.5/library/hashlib.html
    .. _`pickle`: https://docs.python.org/3/library/pickle.html

    """

    def __init__(
        self,
        num_perm: int = 128,
        seed: int = 1,
        gpu_mode: Literal["disable", "detect", "always"] = "disable",
        hashfunc: Optional[Callable] = None,
        hashobj: Optional[object] = None,  # Deprecated.
        hashvalues: Optional[ArrayLike] = None,
        permutations: Optional[Union[tuple[ArrayLike, ArrayLike], ArrayLike]] = None,
        scheme: Optional[Literal["affine32", "affine64", "legacy"]] = None,
    ) -> None:
        if scheme is None:
            # Hash values and permutation parameters carry no trace of the
            # scheme that produced them (e.g. legacy values fit the affine32
            # range), so a default here would silently mislabel pre-2.0.0
            # state and defeat the cross-scheme comparison guards.
            if hashvalues is not None or permutations is not None:
                raise ValueError(
                    "scheme must be specified explicitly when initializing from existing "
                    "hash values or permutations: pass the scheme of the MinHash they came "
                    "from, or scheme='legacy' for values created by datasketch before 2.0.0."
                )
            scheme = _SCHEME_AFFINE32
        elif scheme not in _VALID_SCHEMES:
            raise ValueError("scheme must be one of %s, got %r" % (", ".join(_VALID_SCHEMES), scheme))
        self.scheme = scheme
        parsed_hashvalues = None
        if hashvalues is not None:
            parsed_hashvalues = self._parse_hashvalues(hashvalues)
            num_perm = len(parsed_hashvalues)
        if num_perm < 1:
            raise ValueError("num_perm must be positive")
        if num_perm > _hash_range:
            # Because 1) we don't want the size to be too large, and
            # 2) we are using 4 bytes to store the size value
            raise ValueError(
                "Cannot have more than %d number of permutation functions"
                % _hash_range
            )
        self.seed = seed
        self.num_perm = num_perm
        # Check the hash function.
        if hashfunc is None:
            hashfunc = sha1_hash64 if scheme == _SCHEME_AFFINE64 else sha1_hash32
        if not callable(hashfunc):
            raise ValueError("The hashfunc must be a callable.")
        self.hashfunc = hashfunc
        # Check for use of hashobj and issue warning.
        if hashobj is not None:
            warnings.warn("hashobj is deprecated, use hashfunc instead.", DeprecationWarning, stacklevel=2)
        # Initialize hash values
        if parsed_hashvalues is not None:
            self.hashvalues = parsed_hashvalues
        else:
            self.hashvalues = self._init_hashvalues(num_perm)
        # Initialize permutation function parameters
        if permutations is not None:
            self.permutations = self._parse_permutations(permutations)
        else:
            self.permutations = self._init_permutations(num_perm)
        if len(self) != len(self.permutations[0]):
            raise ValueError("Numbers of hash values and permutations mismatch")

        # GPU state
        self._gpu_mode: Literal["disable", "detect", "always"] = gpu_mode
        self._a_gpu = None
        self._b_gpu = None

    def _ensure_gpu_caches(self) -> None:
        """Cache permutation arrays on device. Call only when GPU is available."""
        if self._a_gpu is None or self._b_gpu is None:
            a, b = self.permutations
            dtype = cp.uint32 if self.scheme == _SCHEME_AFFINE32 else cp.uint64
            self._a_gpu = cp.asarray(a, dtype=dtype)
            self._b_gpu = cp.asarray(b, dtype=dtype)

    def _init_hashvalues(self, num_perm: int) -> np.ndarray:
        if self.scheme == _SCHEME_LEGACY:
            return np.full(num_perm, _max_hash, dtype=np.uint64)
        return np.full(num_perm, _SCHEME_MAX_HASHES[self.scheme], dtype=_SCHEME_DTYPES[self.scheme])

    def _init_permutations(self, num_perm: int) -> np.ndarray:
        # Only plain integers: a seed of None must give different permutations every time.
        if type(self.seed) is not int or type(num_perm) is not int or num_perm > _MAX_CACHED_NUM_PERM:
            return _generate_permutations(self.seed, num_perm, self.scheme)
        key = (self.seed, num_perm, self.scheme)
        permutations = _permutations_cache.get(key)
        if permutations is None:
            permutations = _generate_permutations(*key)
            if len(_permutations_cache) >= _MAX_CACHED_PERMUTATIONS:
                _permutations_cache.clear()
            _permutations_cache[key] = permutations
        # Copy, so that changing the permutations of one MinHash does not change another.
        return permutations.copy(order="K")

    def _to_scheme_array(self, values, what: str) -> np.ndarray:
        """Convert values to an array of the scheme's dtype without loss.

        Sequences of Python ints are converted with an explicit dtype: dtype
        inference would pick float64 when values above 2^63 are mixed with
        smaller ones, silently rounding 64-bit hash values.
        """
        if isinstance(values, np.ndarray):
            if (
                values.dtype.kind in "iu"
                and values.size
                and (int(values.max()) > int(_SCHEME_MAX_HASHES[self.scheme]) or int(values.min()) < 0)
            ):
                raise ValueError("%s out of range for scheme %r" % (what, self.scheme))
            return values.astype(_SCHEME_DTYPES[self.scheme])
        try:
            return np.array(values, dtype=_SCHEME_DTYPES[self.scheme])
        except OverflowError as err:
            raise ValueError("%s out of range for scheme %r: %s" % (what, self.scheme, err)) from err

    def _parse_hashvalues(self, hashvalues) -> np.ndarray:
        if self.scheme == _SCHEME_LEGACY:
            parsed = np.array(hashvalues, dtype=np.uint64)
        else:
            parsed = self._to_scheme_array(hashvalues, "hash values")
        if parsed.ndim != 1:
            raise ValueError("hashvalues must be a 1-dimensional array")
        return parsed

    def _parse_permutations(self, permutations):
        if self.scheme == _SCHEME_LEGACY:
            return permutations
        dtype = _SCHEME_DTYPES[self.scheme]
        if (
            isinstance(permutations, np.ndarray)
            and permutations.dtype == dtype
            and permutations.ndim == 2
            and permutations.shape[0] == 2
        ):
            # Already in canonical form (e.g. from copy()/union()/bulk()):
            # share the array across sketches like the legacy scheme does,
            # instead of duplicating ~2 * num_perm values per sketch.
            parsed = permutations
        else:
            a = self._to_scheme_array(permutations[0], "permutation parameters")
            b = self._to_scheme_array(permutations[1], "permutation parameters")
            parsed = np.array([a, b])
        if np.any(parsed[0] & dtype(1) == 0):
            raise ValueError("all `a` permutation parameters must be odd for scheme %r" % self.scheme)
        return parsed

    def _hash_input_array(self, hvs) -> np.ndarray:
        """Convert hash function outputs to an array of the scheme's dtype,
        with a helpful error if a value does not fit the scheme width.
        """
        try:
            return np.array(hvs, dtype=_SCHEME_DTYPES[self.scheme])
        except OverflowError as err:
            raise ValueError(
                "hashfunc returned a value out of range for scheme %r: %s. "
                "Use a hash function matching the scheme width, or scheme='affine64' "
                "for 64-bit hash values." % (self.scheme, err)
            ) from err

    def update(self, b) -> None:
        """Update this MinHash with a new value.
        The value will be hashed using the hash function specified by
        the `hashfunc` argument in the constructor.

        Args:
            b: The value to be hashed using the hash function specified.

        Example:
            To update with a new string value (using the default SHA1 hash
            function, which requires bytes as input):

            .. code-block:: python

                minhash = Minhash()
                minhash.update("new value".encode("utf-8"))

            We can also use a different hash function, for example, `pyfarmhash`:

            .. code-block:: python

                import farmhash


                def _hash_32(b):
                    return farmhash.hash32(b)


                minhash = MinHash(hashfunc=_hash_32)
                minhash.update("new value")

        """
        hv = self.hashfunc(b)
        a, b = self.permutations
        if self.scheme == _SCHEME_LEGACY:
            phv = np.bitwise_and((a * hv + b) % _mersenne_prime, _max_hash)
        else:
            # A 1-element array rather than a scalar: numpy warns on scalar
            # overflow, while array arithmetic wraps silently as intended.
            hv = _fmix(self._hash_input_array([hv]), _SCHEME_WIDTHS[self.scheme])
            phv = a * hv + b
        self.hashvalues = np.minimum(phv, self.hashvalues)

    def update_batch(self, b: Iterable) -> None:
        """Update this MinHash with new values.
        The values will be hashed using the hash function specified by
        the `hashfunc` argument in the constructor.

        Notes:
            - Hashing of input values always runs on CPU.
            - Permutations are reduced in blocks to limit temporary memory.
            - Permutation application + min-reduction may run on GPU
            depending on `gpu_mode`:
                'disable' : CPU
                'detect'  : GPU if available else CPU
                'always'  : GPU (error if unavailable)

        Args:
            b (Iterable): Values to be hashed using the hash function specified.

        Examples:
            Basic usage with string values (default SHA1 hash, requires bytes):

            .. code-block:: python

                from datasketch import MinHash

                m = MinHash()
                m.update_batch([s.encode("utf-8") for s in ["token1", "token2"]])

            Using GPU mode if available:

            .. code-block:: python

                from datasketch import MinHash

                m = MinHash(num_perm=256, gpu_mode="detect")
                m.update_batch([b"token1", b"token2"])

        """
        if self._gpu_mode == "detect":
            # An empty batch must not populate the CUDA availability cache.
            values = iter(b)
            try:
                first = next(values)
            except StopIteration:
                return
            b = chain((first,), values)

        if self._gpu_mode == "always" or (self._gpu_mode == "detect" and _gpu_available()):
            block_size = max(1, min(1_048_576, _GPU_BLOCK_BYTES // self.hashvalues.nbytes))
            values = iter(b)
            minima_gpu = None
            while hv_list := [self.hashfunc(value) for value in islice(values, block_size)]:
                if minima_gpu is None:
                    if self._gpu_mode == "always" and not _gpu_available():
                        raise RuntimeError("GPU mode 'always' requested but CuPy/CUDA device is unavailable.")
                    self._ensure_gpu_caches()
                    minima_gpu = cp.asarray(self.hashvalues)
                if self.scheme == _SCHEME_LEGACY:
                    hv_gpu = cp.asarray(hv_list, dtype=cp.uint64).reshape(-1, 1)
                    phv_gpu = (hv_gpu * self._a_gpu + self._b_gpu) % cp.uint64(_mersenne_prime)
                    phv_gpu = cp.bitwise_and(phv_gpu, cp.uint64(_max_hash))
                else:
                    # Validate and convert on CPU, then transfer to device.
                    hv_gpu = cp.asarray(self._hash_input_array(hv_list)).reshape(-1, 1)
                    hv_gpu = _fmix(hv_gpu, _SCHEME_WIDTHS[self.scheme])
                    phv_gpu = hv_gpu * self._a_gpu + self._b_gpu
                minima_gpu = cp.minimum(minima_gpu, cp.min(phv_gpu, axis=0))
                del phv_gpu
            # Keep the sketch unchanged if a later block fails.
            if minima_gpu is not None:
                self.hashvalues = cp.asnumpy(minima_gpu).astype(_SCHEME_DTYPES[self.scheme], copy=False)
            return

        # Bound both the permutation matrix and the list of Python hashes for narrow sketches.
        block_size = max(1, min(65_536, _CPU_BLOCK_BYTES // self.hashvalues.nbytes))
        values = iter(b)
        a, offsets = self.permutations
        minima = self.hashvalues
        while hv_list := [self.hashfunc(value) for value in islice(values, block_size)]:
            if self.scheme == _SCHEME_LEGACY:
                hv = np.array(hv_list, dtype=np.uint64, ndmin=2).T
                phv = (hv * a + offsets) % _mersenne_prime
                phv = np.bitwise_and(phv, _max_hash)
            else:
                hv = self._hash_input_array(hv_list).reshape(-1, 1)
                hv = _fmix(hv, _SCHEME_WIDTHS[self.scheme])
                phv = hv * a + offsets
            # Keep the sketch unchanged if a later block fails.
            minima = np.minimum(minima, phv.min(axis=0))
            del phv
        self.hashvalues = minima

    def jaccard(self, other: MinHash) -> float:
        """Estimate the `Jaccard similarity`_ (resemblance) between the sets
        represented by this MinHash and the other.

        Args:
            other (MinHash): The other MinHash.

        Returns:
            float: The Jaccard similarity, which is between 0.0 and 1.0.

        Raises:
            ValueError: If the two MinHashes have different numbers of
                permutation functions, different seeds, or different
                permutation schemes.

        """
        if getattr(other, "scheme", None) != self.scheme:
            raise ValueError(
                "Cannot compute Jaccard given MinHash with different permutation schemes"
            )
        if other.seed != self.seed:
            raise ValueError(
                "Cannot compute Jaccard given MinHash with different seeds"
            )
        if len(self) != len(other):
            raise ValueError(
                "Cannot compute Jaccard given MinHash with different numbers of permutation functions"
            )
        return float(np.count_nonzero(self.hashvalues == other.hashvalues)) / float(len(self))

    def count(self) -> float:
        """Estimate the cardinality count based on the technique described in
        `this paper <http://ieeexplore.ieee.org/stamp/stamp.jsp?arnumber=365694>`_.

        Returns:
            int: The estimated cardinality of the set represented by this MinHash.

        """
        k = len(self)
        return float(k) / np.sum(self.hashvalues / float(_SCHEME_MAX_HASHES[self.scheme])) - 1.0

    def merge(self, other: MinHash) -> None:
        """Merge the other MinHash with this one, making this one the union
        of both.

        Args:
            other (MinHash): The other MinHash.

        Raises:
            ValueError: If the two MinHashes have different numbers of
                permutation functions, different seeds, or different
                permutation schemes.

        """
        if getattr(other, "scheme", None) != self.scheme:
            raise ValueError(
                "Cannot merge MinHash with different permutation schemes"
            )
        if other.seed != self.seed:
            raise ValueError(
                "Cannot merge MinHash with different seeds"
            )
        if len(self) != len(other):
            raise ValueError(
                "Cannot merge MinHash with different numbers of permutation functions"
            )
        self.hashvalues = np.minimum(other.hashvalues, self.hashvalues)

    def digest(self) -> np.ndarray:
        """Export the hash values, which is the internal state of the
        MinHash.

        Returns:
            numpy.ndarray: The hash values which is a Numpy array.

        """
        return copy.copy(self.hashvalues)

    def is_empty(self) -> bool:
        """Returns:
        bool: If the current MinHash is empty - at the state of just
            initialized.

        """
        return not np.any(self.hashvalues != _SCHEME_MAX_HASHES[self.scheme])

    def clear(self) -> None:
        """Clear the current state of the MinHash.
        All hash values are reset.
        """
        self.hashvalues = self._init_hashvalues(len(self))

    def copy(self) -> MinHash:
        """Return a copy; preserves gpu_mode (rehydrates caches lazily)."""
        return MinHash(
            seed=self.seed,
            hashfunc=self.hashfunc,
            hashvalues=self.digest(),
            permutations=self.permutations,
            gpu_mode=self._gpu_mode,
            scheme=self.scheme,
        )

    def __len__(self) -> int:
        """Returns:
        int: The number of hash values.

        """
        return len(self.hashvalues)

    def __eq__(self, other: MinHash) -> bool:
        """Returns:
        bool: If their schemes, seeds and hash values are all equal then two are equivalent.

        """
        return (
            type(self) is type(other)
            and self.scheme == other.scheme
            and self.seed == other.seed
            and np.array_equal(self.hashvalues, other.hashvalues)
        )

    @staticmethod
    def _union_hashvalues(sketches: Iterable[MinHash]) -> np.ndarray:
        # Reducing a list of arrays would first stack every sketch into
        # a dense matrix. Keep just one independent row of running minima.
        inputs = iter(sketches)
        values = next(inputs).hashvalues.copy()
        for sketch in inputs:
            np.minimum(values, sketch.hashvalues, out=values)
        return values

    @classmethod
    def union(cls, *mhs: MinHash) -> MinHash:
        """Create a MinHash which is the union of the MinHash objects passed as arguments.

        Args:
            *mhs (MinHash): The MinHash objects to be united. The argument list length is variable,
                but must be at least 2.

        Returns:
            MinHash: a new union MinHash.

        Raises:
            ValueError: If the number of MinHash objects passed as arguments is less than 2,
                or if the MinHash objects passed as arguments have different seeds,
                different numbers of permutation functions, or different
                permutation schemes.

        Example:

            .. code-block:: python

                from datasketch import MinHash
                import numpy as np

                m1 = MinHash(num_perm=128)
                m1.update_batch(np.random.randint(low=0, high=30, size=10))

                m2 = MinHash(num_perm=128)
                m2.update_batch(np.random.randint(low=0, high=30, size=10))

                # Union m1 and m2.
                m = MinHash.union(m1, m2)

        """
        if len(mhs) < 2:
            raise ValueError("Cannot union less than 2 MinHash")
        num_perm = len(mhs[0])
        seed = mhs[0].seed
        scheme = mhs[0].scheme
        if any((seed != m.seed or num_perm != len(m) or scheme != m.scheme) for m in mhs):
            raise ValueError(
                "The unioning MinHash must have the same seed, number of permutation functions and scheme"
            )
        hashvalues = cls._union_hashvalues(mhs)
        permutations = mhs[0].permutations
        return cls(
            num_perm=num_perm,
            seed=seed,
            hashfunc=mhs[0].hashfunc,
            hashvalues=hashvalues,
            permutations=permutations,
            gpu_mode=mhs[0]._gpu_mode,
            scheme=scheme,
        )

    _BULK_TILE_BYTES = 512 * 1024

    def _fast_clone_with(self, hashvalues: np.ndarray) -> MinHash:
        clone = object.__new__(MinHash)
        clone.scheme = self.scheme
        clone.seed = self.seed
        clone.num_perm = self.num_perm
        clone.hashfunc = self.hashfunc
        clone.hashvalues = hashvalues
        clone.permutations = self.permutations
        clone._gpu_mode = self._gpu_mode
        clone._a_gpu = None
        clone._b_gpu = None
        return clone

    @staticmethod
    def _eval_permutations_into(
        view: np.ndarray,
        hv_chunk: np.ndarray,
        a: np.ndarray,
        offsets: np.ndarray,
        is_legacy: bool,
    ) -> None:
        np.multiply(hv_chunk[:, None], a, out=view)
        np.add(view, offsets, out=view)
        if is_legacy:
            np.remainder(view, _mersenne_prime, out=view)
            np.bitwise_and(view, _max_hash, out=view)

    @classmethod
    def bulk(cls, b: Iterable, **minhash_kwargs) -> list[MinHash]:
        """Compute MinHashes in bulk. This method avoids unnecessary
        overhead when initializing many minhashes by reusing the initialized
        state.

        Args:
            b (Iterable): An Iterable of lists of bytes, each list is
                hashed in to one MinHash in the output.
            **minhash_kwargs: Keyword arguments used to initialize MinHash,
                will be used for all minhashes.

        Returns:
            list[datasketch.MinHash]: A list of computed MinHashes.

        Example:

            .. code-block:: python

                from datasketch import MinHash

                data = [[b"token1", b"token2", b"token3"], [b"token4", b"token5", b"token6"]]
                minhashes = MinHash.bulk(data, num_perm=64)

        """
        m = cls(**minhash_kwargs)
        if (
            cls is not MinHash
            or m._gpu_mode == "always"
            or (m._gpu_mode == "detect" and _gpu_available())
            or type(m.hashvalues) is not np.ndarray
            or m.hashvalues.ndim != 1
        ):
            return list(cls.generator(b, **minhash_kwargs))

        a, offsets = m.permutations
        hv0 = m.hashvalues
        hashfunc = m.hashfunc
        scheme = m.scheme
        num_perm = m.num_perm
        dtype = _SCHEME_DTYPES[scheme]
        is_legacy = scheme == _SCHEME_LEGACY
        width = 0 if is_legacy else _SCHEME_WIDTHS[scheme]
        is_default_init = bool(np.all(hv0 == _SCHEME_MAX_HASHES[scheme]))
        max_tile_rows = max(1, min(16_384, cls._BULK_TILE_BYTES // max(1, hv0.nbytes)))
        buf = np.empty((max_tile_rows, num_perm), dtype=dtype)

        res: list[MinHash] = []
        doc_hvs: list = []
        doc_lens: list[int] = []
        total = 0

        def flush() -> None:
            nonlocal total
            if not doc_lens:
                return
            all_hv = m._hash_input_array(doc_hvs)
            if not is_legacy:
                all_hv = _fmix(all_hv, width)
            pos = 0
            n_docs = len(doc_lens)
            d_idx = 0
            while d_idx < n_docs:
                first_len = doc_lens[d_idx]
                if pos + first_len <= max_tile_rows:
                    tile_start = pos
                    tile_end = pos + first_len
                    d_end = d_idx + 1
                    while d_end < n_docs and (tile_end + doc_lens[d_end]) - tile_start <= max_tile_rows:
                        tile_end += doc_lens[d_end]
                        d_end += 1
                    tile_rows = tile_end - tile_start
                    view = buf[:tile_rows]
                    cls._eval_permutations_into(view, all_hv[tile_start:tile_end], a, offsets, is_legacy)
                    n_tile_docs = d_end - d_idx
                    if is_default_init:
                        same_len = True
                        for k_i in range(d_idx + 1, d_end):
                            if doc_lens[k_i] != first_len:
                                same_len = False
                                break
                        if same_len:
                            if first_len == 1:
                                mins = view.copy()
                            else:
                                mins = view.reshape(n_tile_docs, first_len, num_perm).min(axis=1)
                        else:
                            starts = np.empty(n_tile_docs, dtype=np.intp)
                            rel = 0
                            for k_i in range(n_tile_docs):
                                starts[k_i] = rel
                                rel += doc_lens[d_idx + k_i]
                            mins = np.minimum.reduceat(view, starts, axis=0)
                        for k_i in range(n_tile_docs):
                            res.append(m._fast_clone_with(mins[k_i]))
                    else:
                        rel = 0
                        for k_i in range(d_idx, d_end):
                            dl = doc_lens[k_i]
                            c_hv = np.minimum(view[rel : rel + dl].min(axis=0), hv0)
                            res.append(m._fast_clone_with(c_hv))
                            rel += dl
                    pos = tile_end
                    d_idx = d_end
                else:
                    c_hv = hv0.copy()
                    end_pos = pos + first_len
                    s = pos
                    while s < end_pos:
                        e = min(end_pos, s + max_tile_rows)
                        view = buf[: e - s]
                        cls._eval_permutations_into(view, all_hv[s:e], a, offsets, is_legacy)
                        np.minimum(c_hv, view.min(axis=0), out=c_hv)
                        s = e
                    res.append(m._fast_clone_with(c_hv))
                    pos = end_pos
                    d_idx += 1
            doc_hvs.clear()
            doc_lens.clear()
            total = 0

        for doc in b:
            if isinstance(doc, (list, tuple)):
                n_doc = len(doc)
                if n_doc == 0:
                    flush()
                    res.append(m._fast_clone_with(hv0.copy()))
                    continue
                if n_doc < max_tile_rows:
                    if total + n_doc > max_tile_rows and doc_lens:
                        flush()
                    doc_hvs.extend(hashfunc(w) for w in doc)
                    doc_lens.append(n_doc)
                    total += n_doc
                    continue
                pos_doc = 0
                flush()
                c_hv = hv0.copy()
                while pos_doc < n_doc:
                    end_doc = min(n_doc, pos_doc + max_tile_rows)
                    hv = m._hash_input_array([hashfunc(w) for w in doc[pos_doc:end_doc]])
                    if not is_legacy:
                        hv = _fmix(hv, width)
                    view = buf[: end_doc - pos_doc]
                    cls._eval_permutations_into(view, hv, a, offsets, is_legacy)
                    np.minimum(c_hv, view.min(axis=0), out=c_hv)
                    pos_doc = end_doc
                res.append(m._fast_clone_with(c_hv))
                continue

            doc_iter = iter(doc)
            chunk = list(islice(doc_iter, max_tile_rows))
            chunk_len = len(chunk)
            if chunk_len == 0:
                flush()
                res.append(m._fast_clone_with(hv0.copy()))
                continue
            if chunk_len < max_tile_rows:
                if total + chunk_len > max_tile_rows and doc_lens:
                    flush()
                doc_hvs.extend(hashfunc(w) for w in chunk)
                doc_lens.append(chunk_len)
                total += chunk_len
            else:
                flush()
                c_hv = hv0.copy()
                while chunk:
                    hv = m._hash_input_array([hashfunc(w) for w in chunk])
                    if not is_legacy:
                        hv = _fmix(hv, width)
                    view = buf[: len(chunk)]
                    cls._eval_permutations_into(view, hv, a, offsets, is_legacy)
                    np.minimum(c_hv, view.min(axis=0), out=c_hv)
                    if len(chunk) < max_tile_rows:
                        break
                    chunk = list(islice(doc_iter, max_tile_rows))
                res.append(m._fast_clone_with(c_hv))
        flush()
        return res

    @classmethod
    def generator(cls, b: Iterable, **minhash_kwargs) -> Generator[MinHash, None, None]:
        """Compute MinHashes in a generator. This method avoids unnecessary
        overhead when initializing many minhashes by reusing the initialized
        state.

        Args:
            b (Iterable): An Iterable of lists of bytes, each list is
                hashed in to one MinHash in the output.
            minhash_kwargs: Keyword arguments used to initialize MinHash,
                will be used for all minhashes.

        Returns:
            Generator[MinHash, None, None]: a generator of computed MinHashes.

        Example:

            .. code-block:: python

                from datasketch import MinHash

                data = [[b"token1", b"token2", b"token3"], [b"token4", b"token5", b"token6"]]
                for minhash in MinHash.generator(data, num_perm=64):
                    # do something useful
                    minhash

        """
        m = cls(**minhash_kwargs)
        if (
            cls is not MinHash
            or m._gpu_mode == "always"
            or (m._gpu_mode == "detect" and _gpu_available())
            or type(m.hashvalues) is not np.ndarray
            or m.hashvalues.ndim != 1
        ):
            for _b in b:
                _m = m.copy()
                _m.update_batch(_b)
                yield _m
            return

        a, offsets = m.permutations
        hv0 = m.hashvalues
        hashfunc = m.hashfunc
        scheme = m.scheme
        num_perm = m.num_perm
        dtype = _SCHEME_DTYPES[scheme]
        is_legacy = scheme == _SCHEME_LEGACY
        width = 0 if is_legacy else _SCHEME_WIDTHS[scheme]
        max_tile_rows = max(1, min(16_384, cls._BULK_TILE_BYTES // max(1, hv0.nbytes)))
        buf = np.empty((max_tile_rows, num_perm), dtype=dtype)

        for doc in b:
            if isinstance(doc, (list, tuple)):
                n_doc = len(doc)
                if n_doc == 0:
                    yield m._fast_clone_with(hv0.copy())
                    continue
                if n_doc <= max_tile_rows:
                    hv = m._hash_input_array([hashfunc(w) for w in doc])
                    if not is_legacy:
                        hv = _fmix(hv, width)
                    view = buf[:n_doc]
                    cls._eval_permutations_into(view, hv, a, offsets, is_legacy)
                    yield m._fast_clone_with(np.minimum(view.min(axis=0), hv0))
                    continue
                c_hv = hv0.copy()
                for s in range(0, n_doc, max_tile_rows):
                    e = min(n_doc, s + max_tile_rows)
                    hv = m._hash_input_array([hashfunc(w) for w in doc[s:e]])
                    if not is_legacy:
                        hv = _fmix(hv, width)
                    view = buf[: e - s]
                    cls._eval_permutations_into(view, hv, a, offsets, is_legacy)
                    np.minimum(c_hv, view.min(axis=0), out=c_hv)
                yield m._fast_clone_with(c_hv)
                continue

            doc_iter = iter(doc)
            chunk = list(islice(doc_iter, max_tile_rows))
            chunk_len = len(chunk)
            if chunk_len == 0:
                yield m._fast_clone_with(hv0.copy())
                continue
            hv = m._hash_input_array([hashfunc(w) for w in chunk])
            if not is_legacy:
                hv = _fmix(hv, width)
            view = buf[:chunk_len]
            cls._eval_permutations_into(view, hv, a, offsets, is_legacy)
            c_hv = np.minimum(view.min(axis=0), hv0)
            if chunk_len == max_tile_rows:
                while True:
                    chunk = list(islice(doc_iter, max_tile_rows))
                    if not chunk:
                        break
                    hv = m._hash_input_array([hashfunc(w) for w in chunk])
                    if not is_legacy:
                        hv = _fmix(hv, width)
                    view = buf[: len(chunk)]
                    cls._eval_permutations_into(view, hv, a, offsets, is_legacy)
                    np.minimum(c_hv, view.min(axis=0), out=c_hv)
                    if len(chunk) < max_tile_rows:
                        break
            yield m._fast_clone_with(c_hv)

    # NOTE:
    # CuPy device arrays (`_a_gpu`, `_b_gpu`) are not reliably picklable across
    # environments and can inflate pickle size or fail on machines without CUDA.
    # We therefore drop device state on pickle so round-tripped MinHash objects
    # remain portable; callers can still use `gpu_mode="detect"` to re-enable GPU.
    def __getstate__(self):
        state = self.__dict__.copy()
        # Drop device arrays; keep gpu_mode as-is (portable across envs).
        state["_a_gpu"] = None
        state["_b_gpu"] = None
        return state

    def __setstate__(self, state):
        # MinHash pickled before version 2.0.0 predates permutation schemes
        # and always used the legacy scheme.
        state.setdefault("scheme", _SCHEME_LEGACY)
        # MinHash pickled before version 1.8.0 predates gpu_mode.
        state.setdefault("_gpu_mode", "disable")
        self.__dict__.update(state)
        if self.scheme not in _VALID_SCHEMES:
            raise ValueError("scheme must be one of %s, got %r" % (", ".join(_VALID_SCHEMES), self.scheme))
        self.hashvalues = self._parse_hashvalues(self.hashvalues)
        # After unpickling we remain on CPU until update_batch decides backend.

    # Caches will be recreated on first GPU use via _ensure_gpu_caches().

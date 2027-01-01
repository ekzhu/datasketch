.. _minhash:

MinHash
=======

:py:class:`datasketch.MinHash` lets you estimate the `Jaccard
similarity <https://en.wikipedia.org/wiki/Jaccard_index>`__
(resemblance) between
`sets <https://en.wikipedia.org/wiki/Set_(mathematics)>`__ of
arbitrary sizes in linear time using a small and fixed memory space. It
can also be used to compute Jaccard similarity between data streams.
MinHash is introduced by Andrei Z. Broder in this
`paper <https://www.cs.princeton.edu/courses/archive/spring05/cos598E/bib/CPM%202000.pdf>`__.

.. code:: python

    from datasketch import MinHash

    data1 = ['minhash', 'is', 'a', 'probabilistic', 'data', 'structure', 'for',
             'estimating', 'the', 'similarity', 'between', 'datasets']
    data2 = ['minhash', 'is', 'a', 'probability', 'data', 'structure', 'for',
             'estimating', 'the', 'similarity', 'between', 'documents']

    m1, m2 = MinHash(), MinHash()
    for d in data1:
        m1.update(d.encode('utf8'))
    for d in data2:
        m2.update(d.encode('utf8'))
    print("Estimated Jaccard for data1 and data2 is", m1.jaccard(m2))

    s1 = set(data1)
    s2 = set(data2)
    actual_jaccard = float(len(s1.intersection(s2)))/float(len(s1.union(s2)))
    print("Actual Jaccard for data1 and data2 is", actual_jaccard)

You can adjust the accuracy by customizing the number of permutation
functions used in MinHash.

.. code:: python

    # This will give better accuracy than the default setting (128).
    m = MinHash(num_perm=256)

The standard error of the estimate is at most ``1 / (2 * sqrt(num_perm))``
-- about 0.044 for the default and 0.031 for ``num_perm=256`` -- so
halving the error takes four times the permutations. `How MinHash Works`_
derives this.

Better accuracy costs memory more than it costs update speed. A MinHash
keeps one hash value per permutation function, so memory, serialized
size, and the work of whole-signature operations such as
:py:meth:`datasketch.MinHash.jaccard`,
:py:meth:`datasketch.MinHash.merge`, and LSH indexing all grow linearly
with ``num_perm``. Update time is far less sensitive: applying the
permutations is vectorized and cheap, so hashing the input dominates,
and doubling ``num_perm`` from 128 to 256 adds only about 10-35% to
``update_batch`` time in our measurements. The benchmark below shows how
accuracy and running time depend on the number of permutation functions
(one line per hash function, see `Use Different Hash Functions`_).

.. figure:: /_static/minhash_benchmark.png
   :alt: MinHash benchmark for different hash functions
   :align: center

You can union two MinHash objects using the
:py:meth:`datasketch.MinHash.merge` function. This
makes MinHash useful in parallel MapReduce-style data analysis.

.. code:: python

    # This makes m1 the union of m2 and the original m1.
    m1.merge(m2)

MinHash can be used for estimating the number of distinct elements, or
cardinality. The analysis is presented in `Cohen
1994 <http://ieeexplore.ieee.org/stamp/stamp.jsp?arnumber=365694>`__.

.. code:: python

    # Returns the estimation of the cardinality of
    # all data values seen so far.
    m.count()

If you are handling billions of MinHash objects, consider using
:py:class:`datasketch.LeanMinHash` to reduce your memory footprint. For
sketches that need no further updates, :ref:`b_bit_minhash` cuts storage
further by keeping only the lowest bits of each hash value.

How MinHash Works
-----------------

For simplicity, we first analyze MinHash under an idealized model in
which all possible elements can be sorted in a uniformly random order.
This model is the foundation of MinHash and does not change across
implementations.
`Permutation Schemes`_ then describes how the library approximates
this ordering and what the approximation does to the estimate.

**Model.** Take two sets :math:`A` and :math:`B` with Jaccard similarity

.. math::

   J = \frac{|A \cap B|}{|A \cup B|}

Let :math:`\pi` be a uniformly random ordering of all possible elements:
every element gets a distinct rank, and every ordering is equally
likely. Record, for each set, its lowest-ranked element.

**One ordering gives one sample.** The lowest-ranked element of
:math:`A \cup B` is equally likely to be any element of the union. The
two sets share their lowest-ranked element exactly when that element
lies in both of them, which happens with probability
:math:`|A \cap B| / |A \cup B|`, so

.. math::

   \Pr\left[\min \pi(A) = \min \pi(B)\right] = J

**The estimator.** Use :math:`K` independent random orderings
:math:`\pi_1, \dots, \pi_K`, where :math:`K` is ``num_perm``. The
signature of a set is its :math:`K` minimums. Let :math:`X_k = 1` if the
two signatures agree in slot :math:`k` and :math:`0` otherwise. The
estimate returned by :py:meth:`datasketch.MinHash.jaccard` is the
fraction of agreeing slots:

.. math::

   \hat{J} = \frac{1}{K} \sum_{k=1}^{K} X_k

The :math:`X_k` are independent Bernoulli(:math:`J`) trials, so
:math:`K\hat{J} \sim \mathrm{Binomial}(K, J)`. Everything else follows
from that.

**Expectation and bias.** The ideal estimator is unbiased for every
pair of sets and every :math:`K`:

.. math::

   \mathbb{E}[\hat{J}] &= J \\
   \mathrm{Bias}[\hat{J}] &= \mathbb{E}[\hat{J}] - J = 0

**Variance and error.**

.. math::

   \mathrm{Var}[\hat{J}] &= \frac{J(1-J)}{K} \\
   \mathrm{SE}[\hat{J}] &= \sqrt{\frac{J(1-J)}{K}} \le \frac{1}{2\sqrt{K}}

Because the bias is zero, the mean squared error equals the variance:

.. math::

   \mathrm{MSE}[\hat{J}] = \mathbb{E}\left[(\hat{J}-J)^2\right]
   = \frac{J(1-J)}{K}

Three consequences:

- The error shrinks as :math:`1/\sqrt{K}`. Halving it costs four times
  the slots.
- The absolute error is largest at :math:`J = 0.5` and vanishes as
  :math:`J` approaches 0 or 1.
- The relative error, :math:`\mathrm{SE}/J = \sqrt{(1-J)/(KJ)}`, grows
  as :math:`J` gets small. Low similarities are estimated poorly in
  relative terms.

============  ==========================
``num_perm``  Worst-case standard error
============  ==========================
64            0.063
128           0.044
256           0.031
512           0.022
1024          0.016
============  ==========================

**Tail bound.** Hoeffding's inequality gives a guarantee that does not
depend on :math:`J`:

.. math::

   \Pr\left[\,|\hat{J} - J| \ge \varepsilon\,\right]
   \le 2 e^{-2K\varepsilon^2}

so :math:`K \ge \ln(2/\delta) / (2\varepsilon^2)` slots keep the error
below :math:`\varepsilon` with probability at least :math:`1-\delta`.
For example, :math:`\varepsilon = 0.05` and :math:`\delta = 0.05` need
:math:`K \ge 738`.

**Union.** For any ordering,
:math:`\min(\min \pi(A), \min \pi(B)) = \min \pi(A \cup B)`. The
slot-wise minimum of two signatures is therefore exactly the signature
of :math:`A \cup B`, which is what :py:meth:`datasketch.MinHash.merge`
computes.

Permutation Schemes
-------------------

The analysis in the previous section assumes that every slot orders the
elements uniformly at random. A truly random ordering of all possible
elements is impractical to implement, so the datasketch library
approximates it with a computed permutation function that maps an input
element to an approximately random order. This approximation introduces
new error.

Since version 2.0.0, :py:class:`datasketch.MinHash` supports three
permutation schemes, selected with the ``scheme`` constructor argument:
``"affine32"`` (the default), ``"affine64"``, and ``"legacy"``.

The Affine Permutation Scheme
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. figure:: /_static/minhash/affine_scheme.svg
   :alt: The affine permutation scheme, from input value to signature
   :align: center

Every value passed to :meth:`datasketch.MinHash.update` or
:meth:`datasketch.MinHash.update_batch` moves through four steps:

1. The hash function maps the value to a hash value ``h`` of the scheme
   width ``w``: 32 bits for ``"affine32"``, 64 bits for ``"affine64"``.
2. ``h`` is mixed once with the `MurmurHash3 finalizer
   <https://github.com/aappleby/smhasher/blob/master/src/MurmurHash3.cpp>`__
   (``fmix``), a fixed bijection that spreads every input bit over the
   whole word. This protects the estimate when the hash function is weak
   relative to the input, for example sequential integer keys under an
   identity hash function.
3. Each of the ``num_perm`` permutations maps the mixed value ``h'`` to
   ``a_k * h' + b_k mod 2**w``, computed in ``w``-bit unsigned arithmetic
   whose wraparound is the modulo. The multiplier ``a_k`` is odd, so the
   map is a bijection on ``[0, 2**w)``: distinct hash values can never
   collide after permutation.
4. Each slot of the signature keeps the minimum value its permutation has
   seen: ``hashvalues[k] = min(hashvalues[k], a_k * h' + b_k)``.

Under ideal random orderings, two sets place the same value in slot
``k`` with probability equal to their Jaccard similarity :math:`J`, so
the fraction of matching slots estimates it (see `How MinHash Works`_).
The affine scheme keeps most of that analysis. The coefficients of
different slots are drawn independently, so the slots are still
independent trials and the number of matching slots is still binomial.
What changes is the per-slot match probability: it is some :math:`q`
that need not equal :math:`J`. With :math:`K` = ``num_perm``:

.. math::

   \mathbb{E}[\hat{J}] &= q \\
   \mathrm{Bias}[\hat{J}] &= q - J \\
   \mathrm{Var}[\hat{J}] &= \frac{q(1-q)}{K}

.. math::

   \mathrm{MSE}[\hat{J}]
   = \underbrace{\frac{q(1-q)}{K}}_{\text{sampling noise}}
   + \underbrace{(q - J)^2}_{\text{bias}}

Because ``fmix`` and every permutation are bijections, neither step adds
collisions of its own. The only way two different elements can become
indistinguishable is a collision in the input hash. Write :math:`J_h`
for the Jaccard similarity of the sets *after input hashing*. Then
:math:`q \approx J_h`, and the bias is approximately :math:`J_h - J`.
The two terms of the error respond to different parameters:

- Sampling noise is random, is present at every set size, and shrinks
  with ``num_perm``.
- Bias is systematic and does not depend on ``num_perm`` at all. The
  part that comes from input-hash collisions, :math:`J_h - J`, grows
  with set size, and only a wider hash reduces it.

Two caveats apply to this analysis:

- A family of affine maps is far smaller than the set of all orderings,
  so :math:`q \approx J_h` is an approximation rather than an identity.
  For particular sets :math:`q` can differ from :math:`J_h` even when
  no hash values collide, and that part of the bias depends on the sets
  rather than on their size or the hash width. The ``fmix`` step exists
  to keep it small, and the experiment below shows ``affine32`` tracking
  the predicted value.
- The expectations are taken over the random choice of coefficients,
  which the seed fixes. All sketches built with the same seed share the
  same coefficients. That is what makes them comparable, but it also
  means errors of different pairs can be correlated. Positive
  correlations can make averaging estimates across pairs less effective
  than averaging independent estimates.

**Choosing between affine32 and affine64.** The scheme width ``w`` is
the width of the input hash space, and that space is the scheme's one
capacity limit. The hash function gives every element a ``w``-bit
fingerprint. With ``w = 32`` there are only about 4.3 billion distinct
fingerprints, so as sets grow toward that size, more and more
*different* elements receive the *same* fingerprint -- and the sketch
cannot tell such elements apart. Two sets with no elements in common
therefore still share some fingerprints, and their estimated similarity
rises above zero through no fault of the permutations. This unavoidable
baseline is the *saturation floor*: the similarity that input-hash
collisions alone create, and the level below which no permutation
scheme can reach.

We can compute the floor. Recall that :math:`J_h` is the Jaccard
similarity of the two sets *after input hashing*, that is, the
similarity of their fingerprint sets :math:`h(A)` and :math:`h(B)`.
The sketch only ever sees fingerprints, so we are estimating
:math:`J_h` rather than the true similarity :math:`J`. We therefore
want the gap :math:`J_h - J`, which is the bias that collisions add. For
disjoint sets :math:`J = 0`, and the gap is the floor itself.

To find :math:`J_h`, let :math:`M = 2^w` be the number of possible input
hash values, that is, the size of the space that we hash elements into.
When we hash :math:`n` distinct elements, we get about
:math:`D(n) = M\,(1 - e^{-n/M})` distinct fingerprints, fewer than
:math:`n` because some elements collide. We count the fingerprints the
two sets share as
:math:`|h(A) \cap h(B)| = |h(A)| + |h(B)| - |h(A \cup B)|`, so the
similarity after hashing is

.. math::

   J_h \approx
   \frac{D(|A|) + D(|B|) - D(|A \cup B|)}{D(|A \cup B|)}

Here we treat fingerprints as uniform random draws and use the expected
number of distinct fingerprints. The :math:`J_h` we predict this way is
never below :math:`J`: on average, collisions make sets look more
similar.

We subtract :math:`J` to get the bias. Let :math:`a` and :math:`b` be
the number of elements found only in :math:`A` and only in :math:`B`,
and :math:`i` the number found in both. For sets that are small relative
to :math:`M`, we predict a bias of

.. math::

   J_h - J \approx \frac{ab + i\,(a+b)/2}{M\,(a + b + i)}

For two disjoint sets of :math:`n` elements each, :math:`J = 0` and we
can simplify the formula for :math:`J_h` to the floor:

.. math::

   J_h &\approx \frac{p}{2 - p} = \tanh\!\left(\frac{n}{2M}\right)
   \approx \frac{n}{2M} \\
   p &= 1 - e^{-n/M}

We can see the floor in the experiment below. We sketch two *disjoint*
sets (true Jaccard similarity 0) of up to 10 billion simulated hash
values each with ``num_perm=128``; the dashed curve is the analytic
32-bit floor. ``affine32`` sits on the floor at every size -- its
permutations add no collisions of their own -- while ``affine64``,
whose 64-bit fingerprints effectively never collide, reads zero
throughout. (The red curve is the scheme used before 2.0.0, covered in
the next section.) See
``benchmark/sketches/minhash_scheme_bias_benchmark.py`` for the
experiment code.

.. figure:: /_static/minhash/scheme_bias.png
   :alt: Estimated Jaccard similarity of two disjoint sets by scheme
   :align: center

   Estimated Jaccard similarity of two disjoint sets versus set size
   (mean of 6--16 seeded trials per point, 95% confidence intervals;
   the per-trial data is in ``scheme_bias_results.json`` next to the
   figure).

In numbers, the 32-bit floor is about +0.001 at 10 million elements per
set, +0.01 at 100 million, and +0.12 at a billion. Hence:

- ``"affine32"`` (the default) stores hash values as ``uint32``. Up to
  roughly 100 million elements per set the floor (at most about +0.01)
  stays below the sampling error of a ``num_perm=128`` signature (about
  0.03-0.04), so for most workloads it gives the same accuracy in half
  the memory.
- ``"affine64"`` runs the same construction over 64-bit hash values:
  twice the signature memory and a somewhat slower update (1.3-2x the
  ``affine32`` update time, depending on platform). Its hash space does
  not saturate at any realistic scale -- the same measurement reads
  0.0000 out to 10 billion elements per set -- so use it once sets grow
  past the tens of millions, or whenever a percent-level positive bias
  matters. Its default hash function is
  :py:func:`datasketch.hashfunc.sha1_hash64`, and a custom ``hashfunc``
  must return 64-bit integers.

.. code:: python

    # 64-bit scheme for billion-scale sets.
    m = MinHash(num_perm=128, scheme="affine64")

MinHash objects created with different schemes cannot be compared, merged,
or unioned: ``jaccard()``, ``merge()`` and ``union()`` raise ``ValueError``
on a scheme mismatch.

Why the legacy scheme was replaced
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The scheme used before 2.0.0 permuted hash values with universal hashing
modulo the Mersenne prime ``2**61 - 1`` and truncated the result to 32
bits. Folding the 61-bit range onto 32 bits turns the combined step into
a random function rather than a permutation: unlike the affine
bijections, it introduces collisions *of its own*, on top of the
input-hash collisions that set the saturation floor
(`issue #212 <https://github.com/ekzhu/datasketch/issues/212>`__). The
red curve in the figure above shows the consequence: at a billion
elements two disjoint sets measure about 0.23 -- nearly twice the floor
-- and the excess bias persists at every scale.

The excess can be predicted in the same way as the floor. Each legacy
slot behaves like an independent random function onto 32 bits, so two
slot minimums that come from different fingerprints can coincide.
Let :math:`M = 2^{32}` again be the number of possible input hash
values, and take :math:`J_h` and :math:`p` as defined for the saturation
floor above. For two disjoint sets of :math:`n` elements each, the
per-slot match probability becomes

.. math::

   q_{\text{legacy}} &\approx J_h + (1 - J_h)\,\tanh\!\left(\frac{p}{2}\right) \\
   &\approx \frac{n}{M} \quad \text{for } n \ll M

which is twice the floor for small sets and about 0.21 at a billion
elements, close to the measured 0.23. Unlike
input-hash collisions, these extra matches are drawn independently in
each slot, but they inflate every slot's match probability equally, so
increasing ``num_perm`` does not remove them.

The affine schemes remove the bias and are also cheaper: end-to-end
``update_batch`` measures about 4x (``affine32``) and 2x (``affine64``)
faster than legacy on x86-64 servers at ``num_perm=256`` -- about 2x and
1.5x on Apple Silicon, where fast 64-bit integer division makes legacy's
modulo step less of a penalty -- and ``affine32`` signatures take half
the memory. ``scheme="legacy"`` remains only for working with sketches
created by earlier versions.
``benchmark/sketches/minhash_update_batch_benchmark.py`` repeats this
comparison on your machine.

Migrating from versions before 2.0.0
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

All hash values produced by the default scheme change in 2.0.0: sketches and
LSH indexes persisted with earlier versions cannot be mixed with newly
created sketches unless you pass ``scheme="legacy"``.

- Pickled ``MinHash``, ``LeanMinHash`` and ``bBitMinHash`` objects and
  ``LeanMinHash`` buffers written by earlier versions load correctly and are
  marked ``scheme="legacy"``; the legacy scheme keeps producing bit-identical
  hash values.
- ``LeanMinHash`` and ``bBitMinHash`` objects with ``scheme="legacy"``
  serialize to the exact same bytes as earlier versions, so they remain
  readable by programs running datasketch 1.x.
- Constructing a sketch from raw values -- ``MinHash(hashvalues=...)``,
  ``MinHash(permutations=...)`` or ``LeanMinHash(seed=..., hashvalues=...)``
  -- now requires passing ``scheme`` explicitly. Hash values carry no trace
  of the scheme that produced them, so a default would silently mislabel
  values stored by 1.x and defeat the cross-scheme guards. Pass
  ``scheme="legacy"`` for values created before 2.0.0.
- LSH indexes (``MinHashLSH``, ``MinHashLSHForest``, ``MinHashLSHEnsemble``,
  ``MinHashLSHBloom``, ``AsyncMinHashLSH``) learn the scheme from the first
  inserted MinHash and raise ``ValueError`` when a MinHash of a different
  scheme is inserted or used as a query. An index attached to pre-existing
  external storage (e.g. Redis) cannot know what scheme the stored data was
  built with and re-learns it on the first insert; until then queries of any
  scheme are accepted unchecked, so rebuilding such indexes is still up to
  you.
- To adopt the new default, recompute sketches from the original data and
  rebuild any persisted LSH index.
- The pre-mix protects against *naturally* structured inputs (for example
  sequential integers combined with a weak or identity hash function), but a
  quality ``hashfunc`` is still recommended; the default SHA1-based functions
  are safe.

Use Different Hash Functions
----------------------------

MinHash by default uses the SHA1 hash function from Python’s built-in
`hashlib <https://docs.python.org/3/library/hashlib.html>`__ library.
You can also change the hash function using the ``hashfunc`` parameter
in the constructor.

.. code:: python

    # Let's use MurmurHash3.
    import mmh3

    # We need to define a new hash function that outputs an unsigned
    # 32-bit integer.
    def _hash_func(d):
        return mmh3.hash(d, signed=False)

    # Use this function in MinHash constructor.
    m = MinHash(hashfunc=_hash_func)

Note that the hash function must produce integers matching the scheme
width: 32-bit values for ``"affine32"`` (the default) and ``"legacy"``,
and 64-bit values for ``"affine64"``.

The benchmark figure near the top of this page compares the default SHA1
with `mmh3 <https://pypi.org/project/mmh3/>`__ (MurmurHash3),
`xxhash <https://pypi.org/project/xxhash/>`__, and
`Farmhash <https://pypi.org/project/pyfarmhash>`__: the accuracy is the
same for all of them, and the running time differences are small because
per-update overhead, not the hash computation, dominates on short
inputs. Hash function choice matters more for long inputs, or when
hashing in bulk outside of :meth:`datasketch.MinHash.update`. You can
run the comparison yourself with
``benchmark/sketches/minhash_benchmark.py``.


GPU usage (experimental)
------------------------

:py:class:`datasketch.MinHash` can optionally run part of
:py:meth:`datasketch.MinHash.update_batch` on a CUDA GPU
via `CuPy <https://cupy.dev/>`_. Hashing and permutation *generation* remain on CPU;
only the permutation application and min-reduction may use the GPU.

Control behavior with the constructor argument ``gpu_mode``:

- ``'disable'`` (default): always CPU.
- ``'detect'``: use GPU if available, otherwise fallback to CPU.
- ``'always'``: require GPU; raises ``RuntimeError`` if no CUDA device is available.

.. code-block:: python

    # Force CPU only
    m = MinHash(num_perm=256, gpu_mode="disable")
    m.update_batch(data)

.. code-block:: python

    # Require GPU (raises RuntimeError if no CUDA device)
    m = MinHash(num_perm=256, gpu_mode="always")
    m.update_batch(data)

**Install.** CuPy is an optional dependency (not installed by default).
See CuPy’s docs for wheels matching your CUDA version, e.g.
``pip install cupy-cuda12x`` for CUDA 12. On machines that have an NVIDIA
driver but no local CUDA Toolkit (typical for cloud GPU containers), use
``pip install "cupy-cuda12x[ctk]"`` so CuPy's JIT can find the CUDA headers;
otherwise ``update_batch`` fails at first use with
``RuntimeError: Failed to find CUDA headers``.

**Runtime comparisons.** The figures below were measured on an NVIDIA
Tesla T4 (CuPy 14.1, CUDA 12.9) with the default ``affine32`` scheme;
results vary by hardware and CuPy version. Because input hashing always
runs on CPU, GPU runtime is dominated by hashing and stays nearly flat
as ``num_perm`` grows -- which is where the speedup over CPU comes from.

.. figure:: /_static/minhash_gpu/minhash_gpu_size_50000.png
   :alt: Runtime comparison CPU vs GPU across num_perm
   :align: center

   Update time for a fixed batch size (``n = 50,000``) as ``num_perm`` grows.
   GPU shows increasing speedups as ``num_perm`` increases because more parallel
   work amortizes transfer/launch overhead.

.. figure:: /_static/minhash_gpu/minhash_gpu_vs_size_k256.png
   :alt: Runtime comparison CPU vs GPU across n
   :align: center

   Update time for a fixed number of permutations (``num_perm = 256``)
   as batch size increases. Small batches are often CPU-favorable due to
   transfer overhead; larger batches benefit from GPU parallelism.

Input hash compatibility
------------------------

When comparing, merging or unioning MinHashes, use the same input hash
function. Datasketch rejects a built-in SHA1 function paired with a custom
function, or a 32-bit SHA1 function paired with the 64-bit one. For two
custom functions it rejects different ``hashfunc_id`` strings when both
are supplied. If either ID is missing, the comparison proceeds unchecked.

Use a stable ID to describe the algorithm, version, seed and input encoding
that determine your custom hash. For example, two separately created
functions can share an ID if they return the same integer for every input:

.. code:: python

    first = MinHash(hashfunc=my_hash, hashfunc_id="example-hash-v1")
    second = MinHash(hashfunc=equivalent_hash, hashfunc_id="example-hash-v1")

An ID is your assertion of compatibility. Change it when the function's
behavior changes. Built-in SHA1 functions ignore the supplied ID.
``copy`` preserves the ID and ``union`` uses the first sketch's function and ID.

LSH indexes remember the hash kind and any known custom ID on insertion.
Queries leave this metadata alone. A ``LeanMinHash`` carries only the scheme
for this check. Older indexes and new clients attached to existing storage
may lack hash metadata, so check the original configuration before reuse.
If you supply explicit permutations, ensure they match across sketches.
Datasketch does not compare the permutation arrays.

Common Issues with MinHash
--------------------------

1. `High estimation error when set sizes differ by a lot <https://github.com/ekzhu/datasketch/issues/85>`__
2. `Use Inclusion–Exclusion Principle (i.e., merge() and count() functions) instead of jaccard() to estimate similarity <https://github.com/ekzhu/datasketch/issues/85>`__
3. `Storing MinHash for later use <https://github.com/ekzhu/datasketch/issues/122>`__

`See more issues <https://github.com/ekzhu/datasketch/issues?utf8=%E2%9C%93&q=minhash>`__

.. _b_bit_minhash:

b-bit MinHash
=============

`b-bit MinHash <http://research.microsoft.com/pubs/120078/wfc0398-liPS.pdf>`__,
by Ping Li and Arnd Christian König, reduces the storage of a MinHash by
keeping only the lowest ``b`` bits of each minimum hash value. At
``b = 1``, the hash values of a 128-permutation sketch pack into 16 bytes
instead of 512; see :ref:`b_bit_minhash_sizes` for the size of the whole
sketch. The price is accuracy: dropping bits makes unrelated minimum
values collide on their remaining bits, and the estimator corrects for
those collisions at the cost of higher variance. The correction works
best when the similarities you care about are high; use a larger ``b``
when you need to resolve lower similarities.

Create a :class:`datasketch.bBitMinHash` from an existing
:class:`datasketch.MinHash`:

.. code:: python

    from datasketch import MinHash, bBitMinHash

    data1 = ['minhash', 'is', 'a', 'probabilistic', 'data', 'structure', 'for',
             'estimating', 'the', 'similarity', 'between', 'datasets']
    data2 = ['minhash', 'is', 'a', 'probability', 'data', 'structure', 'for',
             'estimating', 'the', 'similarity', 'between', 'documents']

    m1, m2 = MinHash(), MinHash()
    for d in data1:
        m1.update(d.encode('utf8'))
    for d in data2:
        m2.update(d.encode('utf8'))

    bm1, bm2 = bBitMinHash(m1, b=1), bBitMinHash(m2, b=1)
    print("Estimated Jaccard for data1 and data2 is", bm1.jaccard(bm2))

A b-bit MinHash is frozen: it cannot be updated with new values and
cannot be used with the LSH indexes in this library. It only compares
with another b-bit MinHash of the same ``b``, seed, and permutation
scheme. Convert a MinHash once it needs no further updates, for example
right before pickling it for storage.

.. _b_bit_minhash_sizes:

Sketch sizes
------------

A 128-permutation sketch with the default ``affine32`` scheme has these
sizes in bytes:

.. list-table::
   :header-rows: 1

   * - Sketch
     - Packed hash values
     - Serialized, ``bytesize()``
     - Array in memory, ``hashvalues.nbytes``
   * - :class:`datasketch.LeanMinHash`
     - 512
     - 528
     - 512
   * - ``b = 1``
     - 16
     - 38
     - 512
   * - ``b = 2``
     - 32
     - 54
     - 512
   * - ``b = 3``
     - 64
     - 86
     - 512
   * - ``b = 4``
     - 64
     - 86
     - 512

* The serialized size adds a header with the parameters to the packed hash
  values. Pickle adds the class name and its own framing on top.
* Hash values are packed in slots of 1, 2, 4, 8, 16 or 32 bits, so
  ``b = 3`` takes as much space as ``b = 4``.
* In memory, each hash value takes 4 bytes for every ``b``. A b-bit MinHash
  saves space in storage and in transfer only.

Accuracy
--------

The plot below shows the Jaccard estimates of 100 sketches of the same
pair of sets, each sketch built with a different set of random hash
functions, for three exact similarities. The runs of each estimator are
sorted by their estimate, so the vertical span of a line shows the
spread of that estimator and its crossing of the dashed line shows the
median; the standard deviation of each estimator is printed in each
panel. LeanMinHash gives the same estimates as the full MinHash. With 128
permutation functions, 2 and 3 bits already track it closely, while 1 bit
shows visibly higher variance. The legend repeats the serialized and array
sizes.

.. figure:: /_static/b_bit_minhash_benchmark.png
   :alt: b-bit MinHash accuracy
   :align: center

You can reproduce this figure with
``benchmark/sketches/b_bit_minhash_benchmark.py``.

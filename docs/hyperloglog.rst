.. _hyperloglog:

HyperLogLog
===========

HyperLogLog is capable of estimating the cardinality (the number of
distinct values) of dataset in a single pass, using a small and fixed
memory space. HyperLogLog is first introduced in this
`paper <http://algo.inria.fr/flajolet/Publications/FlFuGaMe07.pdf>`__ by
Philippe Flajolet, Éric Fusy, Olivier Gandouet and Frédéric Meunier.

.. code:: python

    from datasketch import HyperLogLog

    data1 = ['hyperloglog', 'is', 'a', 'probabilistic', 'data', 'structure', 'for',
    'estimating', 'the', 'cardinality', 'of', 'dataset', 'dataset', 'a']

    h = HyperLogLog()
    for d in data1:
      h.update(d.encode('utf8'))
    print("Estimated cardinality is", h.count())

    # Or update with an iterable of values in one call.
    h_batch = HyperLogLog()
    h_batch.update_batch(d.encode('utf8') for d in data1)
    print("Estimated cardinality is", h_batch.count())

    s1 = set(data1)
    print("Actual cardinality is", len(s1))

As in MinHash, you can also control the accuracy of HyperLogLog by
changing the parameter p.

.. code:: python

    # This will give better accuracy than the default setting (8).
    h = HyperLogLog(p=12)

Interestingly, there is no speed penalty for using higher p value.
However the memory usage is exponential to the p value.

.. figure:: /_static/hyperloglog_benchmark.png
   :alt: HyperLogLog Benchmark

As in MinHash, you can also merge two HyperLogLogs to create a union
HyperLogLog.

.. code:: python

    h1 = HyperLogLog()
    h2 = HyperLogLog()
    h1.update('test'.encode('utf8'))
    # The makes h1 the union of h2 and the original h1.
    h1.merge(h2)
    # This will return the cardinality of the union
    h1.count()

A pickled HyperLogLog keeps its hash function, so a restored sketch
keeps counting the same way. A custom hash function must therefore be
picklable, for example a module-level function rather than a lambda.
``serialize`` and ``deserialize`` store only the registers: a
deserialized sketch uses the default hash function.

Custom hash functions must return unsigned integers. If your function
uses ``int.from_bytes``, pass ``signed=False``. For example, convert a
four-byte digest with ``int.from_bytes(digest, "big", signed=False)`` for
HyperLogLog, or use an eight-byte digest for HyperLogLog++.

If you built sketches with a signed hash function, rebuild them from
the original inputs with the unsigned function before merging them
with new sketches. Stored registers do not contain the original hashes.

.. _hyperloglog_plusplus:

HyperLogLog++
=============

`HyperLogLog++ <http://research.google.com/pubs/pub40671.html>`__ is an
enhanced version of HyperLogLog by Google with the following changes: \*
Use 64-bit hash values instead of the 32-bit used by HyperLogLog \* A
more stable bias correction scheme based on experiments on many datasets
\* Sparse representation (not implemented here)

HyperLogLog++ object shares the same interface as HyperLogLog. So you
can use all the HyperLogLog functions in HyperLogLog++.

.. code:: python

    from datasketch import HyperLogLogPlusPlus

    # Initialize an HyperLogLog++ object.
    hpp = HyperLogLogPlusPlus()
    # Everything else is the same as HyperLogLog


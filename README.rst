.. title:: datasketch: Big Data Looks Small

|datasketch: Big Data Looks Small|
==================================

.. |datasketch: Big Data Looks Small| image:: https://raw.githubusercontent.com/ekzhu/datasketch/7a4186e7e3465d9f0f90c0ba93845bce9dbc4f7c/docs/_static/datasketch.svg
   :alt: datasketch: Big Data Looks Small
   :width: 100%

|rule|\ |pypi| |downloads| |doi| |coverage|\ |rule|

.. |rule| image:: https://raw.githubusercontent.com/ekzhu/datasketch/7a4186e7e3465d9f0f90c0ba93845bce9dbc4f7c/docs/_static/badge-rule.svg?raw=true
   :alt:
   :width: 17.5%

.. |pypi| image:: https://img.shields.io/pypi/v/datasketch?style=flat-square&color=2279b4&label=PyPI
   :alt: PyPI version
   :width: 9.8%
   :target: https://pypi.org/project/datasketch/

.. |downloads| image:: https://img.shields.io/pypi/dm/datasketch?style=flat-square&color=2279b4
   :alt: Monthly downloads
   :width: 16.6%
   :target: https://pepy.tech/project/datasketch

.. |doi| image:: https://img.shields.io/badge/DOI-10.5281%2Fzenodo.598238-2279b4?style=flat-square
   :alt: DOI 10.5281/zenodo.598238
   :width: 21.7%
   :target: https://zenodo.org/doi/10.5281/zenodo.598238

.. |coverage| image:: https://img.shields.io/codecov/c/github/ekzhu/datasketch/master?style=flat-square&color=2279b4&label=coverage
   :alt: Test coverage
   :width: 11.7%
   :target: https://codecov.io/gh/ekzhu/datasketch

**datasketch** is a Python library for finding near duplicates, comparing
sets and counting distinct values. It stores a compact summary called a
*sketch*. You can compare two MinHash sketches without reading the
original sets again.

`Documentation <https://ekzhu.github.io/datasketch/>`__ ·
`Examples <https://github.com/ekzhu/datasketch/tree/master/examples>`__ ·
`API reference <https://ekzhu.github.io/datasketch/documentation.html>`__

Install
-------

Use Python 3.11 or later. The command below also installs NumPy and SciPy.

.. code-block:: bash

    pip install datasketch

Compare two sets
----------------

Two articles share the tags ``python`` and ``data``. Together they have four
distinct tags, so their exact Jaccard similarity is 2/4, or 0.5.

.. code-block:: python

    from datasketch import MinHash

    first = MinHash()
    first.update_batch([b"python", b"data", b"search"])

    second = MinHash()
    second.update_batch([b"python", b"data", b"science"])

    print(first.jaccard(second))  # About 0.55 with the 2.0 defaults

MinHash estimates this ratio from a sample. Increasing ``num_perm`` reduces
sampling error and uses more memory. Use the same ``num_perm``, seed,
hash function and permutation scheme for both sketches.

Choose a sketch
---------------

=====================  =====================================================
Sketch                 Use it to
=====================  =====================================================
`MinHash`_              Estimate Jaccard similarity or count distinct values
`Weighted MinHash`_     Compare vectors of counts using weighted Jaccard
`HyperLogLog`_          Estimate the number of distinct values in a stream
`HyperLogLog++`_        Count distinct values with better small-set accuracy
=====================  =====================================================

Choose an index
---------------

For a large collection, use an index to narrow the search. If you need
exact Jaccard scores, compare each candidate with the query using the
original sets.

========================  =========================  =================================
Index                     Input                      Query
========================  =========================  =================================
`MinHash LSH`_            MinHash, Weighted MinHash  Find sets by Jaccard threshold
`LSHBloom`_               MinHash, Weighted MinHash  Check for a likely duplicate
`MinHash LSH Forest`_     MinHash, Weighted MinHash  Find the k most similar sets
`MinHash LSH Ensemble`_   MinHash                    Find sets by containment
`HNSW`_                   Any                        Find neighbors by custom distance
========================  =========================  =================================

MinHash LSH and MinHash LSH Ensemble support `Redis and Cassandra
<https://ekzhu.github.io/datasketch/lsh.html#minhash-lsh-at-scale>`__.
Install the extra for the backend you use, or the Bloom filter extra
for LSHBloom.

.. code-block:: bash

    pip install "datasketch[redis]"
    pip install "datasketch[cassandra]"
    pip install "datasketch[bloom]"

Upgrading to 2.0
----------------

**Rebuild saved sketches and LSH indexes** to use the new default
``affine32`` scheme. To keep using sketches from earlier versions, create
new ones with ``MinHash(scheme="legacy")``. The schemes produce different
hash values.

The new default reduces the large-set similarity bias described in
`issue #212 <https://github.com/ekzhu/datasketch/issues/212>`__ and
halves signature memory. In the x86-64 benchmark with ``num_perm=256``,
``update_batch`` ran about four times as fast as the legacy scheme.
For sets with billions of elements, consider ``affine64``. See
`permutation schemes <https://ekzhu.github.io/datasketch/minhash.html#permutation-schemes>`__
for the trade-offs.

.. _`MinHash`: https://ekzhu.github.io/datasketch/minhash.html
.. _`Weighted MinHash`: https://ekzhu.github.io/datasketch/weightedminhash.html
.. _`HyperLogLog`: https://ekzhu.github.io/datasketch/hyperloglog.html
.. _`HyperLogLog++`: https://ekzhu.github.io/datasketch/hyperloglog.html#hyperloglog-plusplus
.. _`MinHash LSH`: https://ekzhu.github.io/datasketch/lsh.html
.. _`MinHash LSH Forest`: https://ekzhu.github.io/datasketch/lshforest.html
.. _`MinHash LSH Ensemble`: https://ekzhu.github.io/datasketch/lshensemble.html
.. _`LSHBloom`: https://ekzhu.github.io/datasketch/lshbloom.html
.. _`HNSW`: https://ekzhu.github.io/datasketch/documentation.html#hnsw

Contributing
------------

To run a first test from a checkout with Python 3.11+ and
`uv <https://docs.astral.sh/uv/getting-started/installation/>`__:

.. code-block:: bash

    uv run --locked --extra test python -m pytest test/test_weighted_minhash.py

See ``CONTRIBUTING.md`` in the `repository <https://github.com/ekzhu/datasketch>`__
for the full test suite, benchmarks and pull requests.

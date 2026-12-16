.. title:: datasketch: Big Data Looks Small

|datasketch: Big Data Looks Small|
==================================

.. |datasketch: Big Data Looks Small| image:: https://raw.githubusercontent.com/ekzhu/datasketch/1375570152dd6249340f1aac465e968654bf820f/docs/_static/datasketch.svg
   :alt: datasketch: Big Data Looks Small
   :width: 100%

.. container:: centered

   |rule|\ |downloads|\ |doi|\ |coverage|\ |rule|

.. |rule| image:: https://raw.githubusercontent.com/ekzhu/datasketch/748017ae56aced81aab51987656425128116ab10/docs/_static/badge-rule.svg
   :alt:
   :width: 13%

.. |downloads| image:: https://static.pepy.tech/badge/datasketch/month
   :alt: Monthly downloads
   :width: 22%
   :target: https://pepy.tech/project/datasketch

.. |doi| image:: https://zenodo.org/badge/DOI/10.5281/zenodo.598238.svg
   :alt: DOI 10.5281/zenodo.598238
   :width: 30%
   :target: https://zenodo.org/doi/10.5281/zenodo.598238

.. |coverage| image:: https://codecov.io/gh/ekzhu/datasketch/branch/master/graph/badge.svg
   :alt: Test coverage
   :width: 22%
   :target: https://codecov.io/gh/ekzhu/datasketch

**datasketch** helps you find near duplicates, compare sets and count
distinct values in Python. It summarizes each set as a compact sketch.
Once you have two MinHash sketches, you can estimate how much the sets
overlap without reading the original data again.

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

An index finds likely matches without comparing the query with every
item. If you need an exact score, compare the original sets for each
candidate.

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

We welcome contributions from everyone. Whether you're fixing bugs, adding features, improving documentation, or helping with tests, your contributions are valuable.

Development Setup
^^^^^^^^^^^^^^^^^

The project uses `uv` for fast and reliable Python package management. Follow these steps to set up your development environment:

1. **Install uv**: Follow the official installation guide at https://docs.astral.sh/uv/getting-started/installation/

2. **Clone the repository**:

   .. code-block:: bash

       git clone https://github.com/ekzhu/datasketch.git
       cd datasketch

3. **Set up the environment**:

   .. code-block:: bash

       # Create a virtual environment
       # (Optional: specify Python version with --python 3.x)
       uv venv
       # Activate the virtual environment (optional, uv run commands work without it)
       source .venv/bin/activate

       # Install all dependencies
       uv sync

4. **Verify installation**:

   .. code-block:: bash

       # Run tests to ensure everything works
       uv run pytest

5. **Optional dependencies** (for specific development needs):

   .. code-block:: bash

       # For testing
       uv sync --extra test

       # For Cassandra support
       uv sync --extra cassandra

       # For Redis support
       uv sync --extra redis

       # For all extras
       uv sync --all-extras

Learn more about `uv` at https://docs.astral.sh/uv/

Development Workflow
^^^^^^^^^^^^^^^^^^^^

1. **Fork the repository** on GitHub if you haven't already.

2. **Create a feature branch** for your changes:

   .. code-block:: bash

       git checkout -b feature/your-feature-name
       # Or for bug fixes:
       git checkout -b fix/issue-description

3. **Make your changes** following the project's coding standards.

4. **Run the tests** to ensure nothing is broken:

   .. code-block:: bash

       uv run pytest

5. **Check code quality** with ruff:

   .. code-block:: bash

       # Check for issues
       uvx ruff check .

       # Auto-fix formatting issues
       uvx ruff format .

6. **Commit your changes** with a clear, descriptive commit message:

   .. code-block:: bash

       git commit -m "Add feature: brief description of what was changed"

7. **Push to your fork** and create a pull request on GitHub:

   .. code-block:: bash

       git push origin your-branch-name

8. **Respond to feedback** from maintainers and iterate on your changes.

Guidelines
^^^^^^^^^^

- Follow PEP 8 style guidelines
- Write tests for new features
- Update documentation as needed
- Keep commits focused and atomic
- Be respectful in discussions

For more information, check the `GitHub issues <https://github.com/ekzhu/datasketch/issues>`_ for current priorities or areas needing help. You can also join the discussion on `project roadmap and priorities <https://github.com/ekzhu/datasketch/discussions/252>`_.

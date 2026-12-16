<h1 align="center">datasketch</h1>
<p align="center"><strong>Big Data Looks Small</strong></p>
<p align="center">Estimate similarity, count distinct values and search large datasets in Python.</p>

<p align="center">
  <a href="https://pypi.org/project/datasketch/"><img src="https://img.shields.io/pypi/v/datasketch" alt="PyPI version"></a>
  <a href="https://pepy.tech/project/datasketch"><img src="https://static.pepy.tech/badge/datasketch/month" alt="Monthly downloads"></a>
  <a href="https://codecov.io/gh/ekzhu/datasketch"><img src="https://codecov.io/gh/ekzhu/datasketch/branch/master/graph/badge.svg" alt="Test coverage"></a>
  <a href="https://doi.org/10.5281/zenodo.598238"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.598238-blue" alt="DOI 10.5281/zenodo.598238"></a>
</p>

<p align="center">
  <a href="https://ekzhu.github.io/datasketch/">Documentation</a> ·
  <a href="../examples">Examples</a> ·
  <a href="../README.rst#contributing">Contributing</a> ·
  <a href="../LICENSE">MIT License</a>
</p>

## Install

```sh
pip install datasketch
```

Requires Python 3.11+, NumPy and SciPy. See [installation options](../README.rst#install)
for Redis, Cassandra and Bloom filters.

> [!IMPORTANT]
> **Upgrading to 2.0?** MinHash now defaults to `affine32`. Rebuild saved sketches and
> LSH indexes or use `MinHash(scheme="legacy")` with older data.
> [How the permutation schemes differ](https://ekzhu.github.io/datasketch/minhash.html#permutation-schemes)

## Choose a sketch

| Task | Sketch |
| --- | --- |
| Estimate Jaccard similarity or cardinality | [MinHash](https://ekzhu.github.io/datasketch/minhash.html) |
| Estimate weighted Jaccard similarity | [Weighted MinHash](https://ekzhu.github.io/datasketch/weightedminhash.html) |
| Count distinct values | [HyperLogLog](https://ekzhu.github.io/datasketch/hyperloglog.html) or [HyperLogLog++](https://ekzhu.github.io/datasketch/hyperloglog.html#hyperloglog-plusplus) |

## Choose an index

| Query | Index | Input |
| --- | --- | --- |
| Jaccard threshold | [MinHash LSH](https://ekzhu.github.io/datasketch/lsh.html) or [LSHBloom](https://ekzhu.github.io/datasketch/lshbloom.html) | MinHash or Weighted MinHash |
| Top-k by Jaccard similarity | [MinHash LSH Forest](https://ekzhu.github.io/datasketch/lshforest.html) | MinHash or Weighted MinHash |
| Containment threshold | [MinHash LSH Ensemble](https://ekzhu.github.io/datasketch/lshensemble.html) | MinHash |
| Top-k by a custom distance | [HNSW](https://ekzhu.github.io/datasketch/documentation.html#hnsw) | Any |

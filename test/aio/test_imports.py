"""Import paths and extras of the async API. No database is needed."""

import importlib.metadata
import re
import subprocess
import sys

import pytest

NAMES = ["AsyncMinHashLSH", "AsyncMinHashLSHDeleteSession", "AsyncMinHashLSHInsertionSession"]

# Runs in a new interpreter: a deprecated path warns once per process.
SCRIPT = """
import importlib, sys, warnings

path, names = sys.argv[1], sys.argv[2:]
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    module = importlib.import_module(path)
    exposed = [[getattr(module, name) for name in names] for _ in range(2)]
import datasketch.aio.lsh as source
assert exposed == [[getattr(source, name) for name in names]] * 2
print(sum(f"{path} is deprecated" in str(w.message) for w in caught if w.category is DeprecationWarning))
"""


def deprecation_warnings(path, names):
    """Import names from path twice, check the classes and count the warnings about path."""
    command = [sys.executable, "-c", SCRIPT, path, *names]
    result = subprocess.run(command, capture_output=True, text=True)  # noqa: S603
    assert result.returncode == 0, result.stderr
    return int(result.stdout)


@pytest.mark.parametrize(("path", "names"), [("datasketch", NAMES[:1]), ("datasketch.aio", NAMES)])
def test_public_paths_expose_the_same_classes(path, names):
    assert deprecation_warnings(path, names) == 0


@pytest.mark.parametrize(
    ("path", "name"),
    [
        ("datasketch.experimental", NAMES[0]),
        *[("datasketch.experimental.aio", name) for name in NAMES],
        *[("datasketch.experimental.aio.lsh", name) for name in NAMES],
    ],
)
def test_deprecated_paths_warn_once(path, name):
    assert deprecation_warnings(path, [name]) == 1


def test_experimental_aio_extra_matches_aio():
    """The deprecated experimental_aio extra installs what aio installs."""
    extras = {"aio": set(), "experimental_aio": set()}
    for requirement in importlib.metadata.requires("datasketch"):
        match = re.fullmatch(r"(.+?)\s*;\s*extra == ['\"]([\w-]+)['\"]", requirement)
        # Some build tools write the name with a hyphen.
        name = match and match[2].replace("-", "_")
        if name in extras:
            extras[name].add(match[1])
    assert extras["aio"]
    assert extras["experimental_aio"] == extras["aio"]

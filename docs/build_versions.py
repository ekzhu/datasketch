"""Build the documentation of this checkout and of tagged releases, with a version selector.

Run from the root of the repository:

    uv run --locked --extra bloom --with sphinx --with sphinx-rtd-theme python docs/build_versions.py

The build of this checkout ("dev") stays at the root of the output directory, so
existing URLs keep working. Each release is in a directory named after its tag.
"""

import json
import os
import subprocess
import sys
import tarfile
import tempfile
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "docs" / "_build" / "versions"
# The last release of each major version.
RELEASES = ("v2.1.0", "v1.10.0")


def main():
    """Export the tags and build each version with the configuration of this checkout."""
    with tempfile.TemporaryDirectory() as tmp:
        sources = {"dev": ROOT}
        for tag in RELEASES:
            sources[tag] = Path(tmp) / tag
            archive = subprocess.run(["git", "archive", tag], cwd=ROOT, check=True, capture_output=True).stdout
            with tarfile.open(fileobj=BytesIO(archive)) as tar:
                tar.extractall(sources[tag], filter="data")

        # Sphinx creates the index and search pages in every version.
        pages = {
            name: ["genindex", "search", *sorted(page.stem for page in (source / "docs").glob("*.rst"))]
            for name, source in sources.items()
        }
        for name, source in sources.items():
            output = OUTPUT if name == "dev" else OUTPUT / name
            command = [sys.executable, "-m", "sphinx", "-b", "html", "-c", ROOT / "docs"]
            command += ["-d", Path(tmp) / "doctrees" / name, source / "docs", output]
            if name != "dev":
                # The package reads its version from the installed metadata, which belong to this checkout.
                command += ["-D", "version=" + name[1:], "-D", "release=" + name[1:]]
            env = {**os.environ, "DOCS_VERSION": name, "DOCS_PAGES": json.dumps(pages)}
            # In this directory, autodoc imports the package of the version that is built.
            subprocess.run(command, cwd=source, env=env, check=True)
    print("Open %s" % (OUTPUT / "index.html"))


if __name__ == "__main__":
    main()

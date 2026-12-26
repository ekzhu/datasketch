import json
import os
import runpy
import unittest
from pathlib import Path
from unittest.mock import patch

DOCS = Path(__file__).resolve().parent.parent / "docs"


class TestVersionLinks(unittest.TestCase):
    PAGES = {"dev": ["index", "lsh", "b-bit-minhash"], "v1.10.0": ["index", "lsh"]}

    def _links(self, version, pagename):
        env = {"DOCS_VERSION": version, "DOCS_PAGES": json.dumps(self.PAGES)}
        with patch.dict(os.environ, env):
            conf = runpy.run_path(str(DOCS / "conf.py"))
        # Sphinx gives the path from the current page to the root of its version.
        context = {"pathto": lambda target, resource: "../" * pagename.count("/") + target}
        conf["_link_versions"](None, pagename, "page.html", context, None)
        return dict(context["version_links"])

    def test_same_page(self):
        self.assertEqual(self._links("dev", "lsh"), {"dev": "lsh.html", "v1.10.0": "v1.10.0/lsh.html"})
        self.assertEqual(self._links("v1.10.0", "lsh"), {"dev": "../lsh.html", "v1.10.0": "../v1.10.0/lsh.html"})

    def test_missing_page_falls_back_to_home_page(self):
        self.assertEqual(self._links("dev", "b-bit-minhash")["v1.10.0"], "v1.10.0/index.html")
        self.assertEqual(self._links("v1.10.0", "_modules/datasketch/lsh")["dev"], "../../../index.html")


if __name__ == "__main__":
    unittest.main()

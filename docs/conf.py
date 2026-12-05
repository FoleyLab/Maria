"""Sphinx configuration for the Maria documentation."""

import os
import re
import sys

sys.path.insert(0, os.path.abspath("../src"))

# Read the version without importing maria (which needs Psi4).
with open(os.path.join(os.path.dirname(__file__), "../src/maria/version.py")) as _fh:
    __version__ = re.search(r'__version__ = "([^"]+)"', _fh.read()).group(1)

project = "Maria"
author = "Foley Lab"
copyright = "2026, Foley Lab"
version = release = __version__

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
]

# Psi4 is installed from conda-forge and is not needed to build the docs.
autodoc_mock_imports = ["psi4"]
autodoc_member_order = "bysource"
autodoc_default_options = {"members": True, "show-inheritance": True}
autosummary_generate = True
napoleon_numpy_docstring = True
myst_enable_extensions = ["dollarmath", "colon_fence"]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
exclude_patterns = ["_build", "theory/*.tex"]

html_theme = "furo"
html_title = f"Maria {release}"

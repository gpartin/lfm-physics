# Configuration file for the Sphinx documentation builder.
#
# Full docs: https://www.sphinx-doc.org/en/master/usage/configuration.html

import os
import sys

sys.path.insert(0, os.path.abspath(".."))

# -- Project information -----------------------------------------------------

project = "lfm-physics"
copyright = "2026, Greg D. Partin"
author = "Greg D. Partin"
release = "3.2.0"
version = "3.2"

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_autodoc_typehints",
    "myst_parser",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
nitpicky = True
nitpick_ignore_regex = [
    ("py:class", r"(numpy|np)\.ndarray"),
    ("py:data", r"typing\.Any"),
    ("py:class", r"collections\.abc\.(Callable|Iterable|Mapping)"),
    ("py:class", r"pathlib\.Path"),
    ("py:class", r"(EquationStatus|InputKind|EvidenceKind)"),
    ("py:data", r"Ellipsis"),
]

# -- Options for HTML output -------------------------------------------------

html_theme = "furo"

html_theme_options = {
    "sidebar_hide_name": False,
    "light_css_variables": {
        "color-brand-primary": "#0066cc",
        "color-brand-content": "#0066cc",
    },
    "dark_css_variables": {
        "color-brand-primary": "#00d9ff",
        "color-brand-content": "#00d9ff",
    },
}

# -- Options for autodoc -----------------------------------------------------

autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_typehints_format = "short"
autoclass_content = "both"

# -- Napoleon (NumPy/Google docstring support) --------------------------------

napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = True
napoleon_use_param = True
napoleon_use_rtype = True

# -- MyST (Markdown support) -------------------------------------------------

myst_enable_extensions = ["colon_fence", "deflist"]

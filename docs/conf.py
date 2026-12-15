"""Sphinx configuration for the aik book."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_cargo = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))

project = "aik"
author = "Rangertaha"
copyright = "2026, Rangertaha"
release = _cargo["workspace"]["package"]["version"]
version = release

extensions = [
    "myst_parser",
    "sphinxcontrib.mermaid",
    "sphinx_copybutton",
]

source_suffix = {".md": "markdown"}
root_doc = "index"
exclude_patterns = ["_build", ".venv", "requirements.txt"]

myst_enable_extensions = ["colon_fence", "deflist", "dollarmath", "attrs_inline"]
myst_heading_anchors = 3
myst_fence_as_directive = ["mermaid"]

html_theme = "sphinx_book_theme"
html_title = f"aik {release}"
html_static_path = ["_static"]
html_theme_options = {
    "repository_url": "https://github.com/rangertaha/aik",
    "path_to_docs": "docs",
    "use_repository_button": True,
    "use_edit_page_button": False,
    "show_toc_level": 2,
    "home_page_in_toc": True,
}

copybutton_prompt_text = r"^\$ "
copybutton_prompt_is_regexp = True

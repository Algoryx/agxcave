"""Build the Markdown documentation without importing the simulation runtime.

Use the repository as the source root so README and contributor links resolve:
sphinx-build -c docs -b html . /tmp/agxcave-docs-html
"""

import tomllib
from pathlib import Path


REPOSITORY = Path(__file__).resolve().parents[1]
with (REPOSITORY / "pyproject.toml").open("rb") as metadata:
    release = tomllib.load(metadata)["project"]["version"]

project = "AGXCave"
version = release
root_doc = "docs/index"
source_suffix = {".md": "markdown"}
extensions = ["myst_parser", "sphinx_copybutton", "sphinxcontrib.mermaid"]
myst_heading_anchors = 6
myst_fence_as_directive = ["mermaid"]
html_theme = "pydata_sphinx_theme"
html_title = f"AGXCave {release} documentation"
html_theme_options = {
    "navigation_depth": 3,
    "show_nav_level": 1,
    "show_prev_next": True,
    "announcement": f"Documentation for AGXCave {release}. Development checkouts may differ from this release.",
}
html_show_sourcelink = True
html_extra_path = [str(REPOSITORY / "LICENSE"), str(REPOSITORY / "NOTICE")]

ROOT_PAGES = {"docs", "README.md", "CONTRIBUTING.md", "AGENTS.md", "CLAUDE.md", "decision-log.md", "releaselog.md"}
exclude_patterns = [path.name for path in REPOSITORY.iterdir() if path.name not in ROOT_PAGES]
exclude_patterns += ["docs/conf.py", "docs/**/__pycache__"]
mermaid_version = "11"


def setup(app):
    """Expose a conventional site entry point alongside the repository layout."""
    app.connect("build-finished", write_index)


def write_index(app, exception):
    if exception is None and app.builder.name == "html":
        target = Path(app.outdir) / "index.html"
        target.write_text(
            '<!doctype html><html lang="en"><meta charset="utf-8">'
            '<meta http-equiv="refresh" content="0; url=docs/index.html">'
            "<title>AGXCave documentation</title>"
            '<a href="docs/index.html">AGXCave documentation</a></html>'
        )

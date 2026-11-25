# Development

Start with [Contributing](../../CONTRIBUTING.md), install the `learn` extra as
shown in [Getting started](../guides/getting_started.md), and read the
[developer guidelines](developer_guidelines.md).

- [Developer guidelines](developer_guidelines.md): file headers, asset authoring,
  tests, type checking, change entries, and AGX upgrades.
- [Example scripts](scripts.md): repository-only workflows beyond the main CLI.
- [Memory investigation, 2026-09-02](memory-report-2026-09-02.md): historical
  measurements and the command used to obtain them.
- [Git LFS migration](migrate-to-lfs.md): operational instructions for a coordinated
  history migration and recovery of affected checkouts.
- [Decision log](../../decision-log.md): user-maintained architectural decisions.
- [Release history](../../releaselog.md).

## Documentation maintenance

When changing a command or configuration contract, update its canonical reference
and any affected guide examples in the same change. Keep the section indexes
current when adding or moving pages. Agent entry points link to this same
technical documentation.

Run `python3 scripts/check_docs.py` to check local links and Markdown heading
anchors without AGX. External URLs are outside that check. Documentation directories
are included in the package through `pyproject.toml`; update its data-file entries
when adding another directory. Plans, specifications, and investigation notes
remain in `_plan/`, `_spec/`, and `_research/` in the repository.

## Build the documentation site

From the repository root, use the docs-only dependency group in a separate
virtual environment. This builds the site without importing AGX or installing
learning frameworks:

```bash
UV_PROJECT_ENVIRONMENT=.venv-docs uv run --locked --only-group docs \
  sphinx-build -W --keep-going -c docs -b html . build/docs
```

Open `build/docs/index.html` to view the homepage. To preview over HTTP, run
`python3 -m http.server --directory build/docs 8000` and visit `http://localhost:8000`.
The site includes sidebar navigation, page contents, and search. The documentation is labelled with the package version from
`pyproject.toml`; development checkouts are identified in the banner. CI checks
local links and builds the same HTML as a downloadable artifact. Hosting and
release-version URLs can be selected separately when publishing the site.
Mermaid diagrams use the configured Mermaid JavaScript from its CDN.

For a release, follow the existing release procedure in [AGENTS.md](../../AGENTS.md#releases).
Keep change entries under `changes/`; the release script assembles `releaselog.md`.

[All documentation](../index.md)

```{toctree}
:hidden:
:maxdepth: 2

developer_guidelines
scripts
memory-report-2026-09-02
migrate-to-lfs
../../README
../../CONTRIBUTING
../../AGENTS
../../CLAUDE
../../decision-log
../../releaselog
```

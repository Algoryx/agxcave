# Development

Start with [Contributing](../../CONTRIBUTING.md), install the `learn` extra as
shown in [Getting started](../guides/getting_started.md), and read the
[developer guidelines](developer_guidelines.md).

- [Developer guidelines](developer_guidelines.md): file headers, asset authoring,
  tests, type checking, documentation maintenance, change entries, and AGX upgrades.
- [Documentation maintenance and builds](developer_guidelines.md#documentation-maintenance).
- [Example scripts](scripts.md): repository-only workflows beyond the main CLI.
- [Memory investigation, 2026-09-02](memory-report-2026-09-02.md): historical
  measurements and the command used to obtain them.
- [Git LFS migration](migrate-to-lfs.md): operational instructions for a coordinated
  history migration and recovery of affected checkouts.
- [Decision log](../../decision-log.md): user-maintained architectural decisions.
- [Release history](../../releaselog.md).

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

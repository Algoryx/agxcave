# Publishing to PyPI

The release command builds and validates a source archive and wheel without
installing AGX, Torch, or the learning integrations. It uploads only with
`--publish`. TestPyPI is not used.

## Release configuration

Set the version in `[project]` in `pyproject.toml`, for example `0.1.28a1`.
The script does not change versions, tags, commits, or the releaselog. Prepare
the changelog separately using the repository's release procedure; the current
`update_releaselog.py` script accepts stable `X.Y.Z` versions only.

External dependencies use the same requirement syntax as Python dependencies:

```toml
[tool.agxcave.release]
external-dependencies = ["agx>=2.42.3.1"]
exclude-extras = ["saferl"]
```

Use a minimum AGX version without an upper bound: future AGX versions are assumed
compatible until evidence shows otherwise. This emits
`Requires-External: agx (>=2.42.3.1)` in both distributions. It is informational:
users must install, license, and source AGX separately.

Release builds omit `saferl` from published extras and remove it from `learn`.
The checkout's SafeRL code and development dependencies remain unchanged. Other
direct URL dependencies cause a clear error because PyPI does not accept them.

The two release scripts work around these dependency packaging limitations:
`publish_pypi.py` excludes SafeRL's Git URL dependency in a temporary source copy
and runs the build, validation, and optional upload. `pypi_workaround_requires_external.py` wraps
setuptools because it cannot configure `Requires-External` directly. The wrapper
adds AGX metadata to the distributions and is bundled in the source archive so
consumer rebuilds retain that metadata.

## Manual build and upload

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git LFS.
Run from the repository:

```bash
git lfs pull
uv run --script scripts/publish_pypi.py
```

Only tracked files are copied, using their current working-tree contents. Add
new files to Git before building. The command stages a temporary copy, applies
release configuration, and builds using an included setuptools backend wrapper.
It checks metadata, all wheel RECORD hashes, and the README rendering using Twine.
The wheel is built from the source archive, exercising a consumer's rebuild path.
The source archive contains the wrapper, preserving external metadata on rebuild.

Artifacts are always written to `dist/pypi/`. After the new build passes archive
validation and strict Twine checks, the command clears that directory and replaces
its contents with the new wheel and source archive. A failed build or validation
leaves the previous artifacts intact. Keep only generated release files there.

To build, validate, and upload in one invocation, set a PyPI API token locally
(never commit it) and run:

```bash
read -rsp 'PyPI token: ' UV_PUBLISH_TOKEN
echo
export UV_PUBLISH_TOKEN
uv run --script scripts/publish_pypi.py --publish
unset UV_PUBLISH_TOKEN
```

To upload the exact files already built and reviewed, without rebuilding:

```bash
uv publish --publish-url https://upload.pypi.org/legacy/ dist/pypi/*.whl dist/pypi/*.tar.gz
```

The default 200 MB limit assumes the project belongs to your PyPI organization.
Uploading existing files also needs your PyPI
token. PyPI does not allow replacing an existing release
file with different contents; fix errors using a new version.

## GitHub Action

One-time setup:

1. Create a GitHub environment named `pypi`. If using deployment restrictions,
   allow your release tags as well as any branches used for manual publishing.
   If desired, require review before publishing.
2. Configure a [PyPI Trusted Publisher](https://docs.pypi.org/trusted-publishers/adding-a-publisher/)
   for this repository, workflow filename `publish-pypi.yml`, and environment
   `pypi`. For a first upload, use a
   [pending publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
   with project name `agxcave`.

Pushing a tag matching `[0-9]*.[0-9]*.[0-9]*` to GitHub automatically builds,
validates, and publishes the package. Use version tags without a `v` prefix,
such as `0.1.28` or `0.1.29rc1`. The tag must exactly match `project.version`
in the tagged commit's `pyproject.toml`; a mismatch fails before building.
Prepare the release using the repository's release procedure and tag the final
merged `main` commit. Ensure the GitLab mirror includes tags, or explicitly push
the release tag to the GitHub remote. Creating a GitHub Release is not required.

GitHub pull requests build and validate distributions without publishing.

For a manual run, open **Actions → Publish to PyPI → Run workflow**, select the release branch or
tag, and leave **Upload to PyPI** unchecked for a build-only run. Download the
`pypi-distributions` artifact to inspect the results. Check the upload option to
build, validate, and publish using Trusted Publishing without a stored API token.
Manual runs targeting a tag also check that the tag matches the package version.

The workflow tests the release tooling and fetches Git LFS assets. Run the existing
AGX CI checks on the release commit before publishing; the packaging workflow
does not run simulation tests. The upload job downloads the validated build
artifacts and does not rebuild or execute package code with publishing permissions.

## Archive sizes

The command and GitHub workflow report compressed archive sizes and default to
200 MB per file, matching organization-owned PyPI projects. For a personally
owned project, use `--max-file-size-mb 100` or set the workflow input to `100`.
If your project has a different limit, set the option or input to the actual
limit. The validated files remain available if the size check fails.
See [PyPI storage limits](https://docs.pypi.org/project-management/storage-limits/)
for requesting an increase.

## Release-tool tests

These tests build a tiny package and rebuild its wheel from the source archive;
they do not require a licensed AGX installation:

```bash
uv run --no-project --with pytest --with pytest-xdist --with setuptools \
  --with packaging --with tomlkit --with twine \
  pytest tests/test_publish_pypi.py -n 0
```

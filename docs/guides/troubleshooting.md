# Troubleshooting

Find the section that matches the error or behavior you see. Commands below
assume a repository checkout and uv; in an activated Conda or venv environment,
use `python` and `agxcave` directly instead of `uv run python` and `uv run agxcave`.
For installation instructions, see [Getting started](getting_started.md).

- [AGX modules cannot be imported](#agx-modules-cannot-be-imported)
- [AGX license errors](#agx-license-errors)
- [Repository access denied](#repository-access-denied)
- [Missing or unreadable assets](#missing-or-unreadable-assets)
- [Rendering errors and headless execution](#rendering-errors-and-headless-execution)
- [Conda GLIBCXX_3.4.30 error](#conda-glibcxx_3430-error)

## AGX modules cannot be imported

Errors such as `ModuleNotFoundError: No module named 'agx'` or `'agxSDK'`
usually mean the AGX environment has not been sourced in the shell running
AGX Cave, or Python does not match the installed AGX bindings.

Check the active environment:

```bash
printenv AGX_DIR
uv run python --version
```

If `AGX_DIR` is unset, source the local AGX installation in that same shell.
Adjust the path to your installed compatible version:

```bash
source /opt/Algoryx/AGX-2.42.3.1/setup_env.bash
agxViewer --version
```

Compare the project's Python version with the Python bindings provided by that
AGX build. See the [compatibility requirements](../../README.md#agx-dynamics-compatibility)
and [environment setup](getting_started.md#install). Then verify the imports:

```bash
uv run python -c "import agx, agxSDK; print(agx.__file__)"
```

Sourcing AGX is also required before running simulation tests. If the import
fails with a `GLIBCXX_3.4.30` error instead, see the
[Conda runtime workaround](#conda-glibcxx_3430-error).

## AGX license errors

If AGX imports succeed but starting a simulation reports a license error,
check the full AGX error message. It identifies the licensing problem to
resolve; successfully importing `agx` alone does not verify simulation licensing.

Confirm that the shell uses the intended AGX installation (`printenv AGX_DIR`)
and that a valid AGX Dynamics license is configured and available to that
installation. Retry the simulation after correcting the license setup.
For help with the license itself, contact your AGX license administrator or
Algoryx support and include the error message and AGX version.

## Repository access denied

`Permission denied (publickey)` or an access-denied error during cloning or
installation of a Git dependency indicates a repository authentication or
permission problem.

Check read access without cloning:

```bash
git ls-remote git@git.algoryx.se:algoryx/external/xscave/agxcave.git HEAD
```

Use the same repository URL as your clone command or dependency declaration.
If access fails, check that your SSH key is registered with the Git host and
that your account has access to the repository. Once this check succeeds,
retry the [installation](getting_started.md#install) or
[Git dependency setup](external_projects.md#add-the-dependency).

## Missing or unreadable assets

If a model or bundled policy cannot be loaded, first check that the path exists.
Commands using `pretrained/` paths assume the repository root; installed
packages use [different policy paths](external_projects.md#paths-outside-an-agx-cave-checkout).

If the file exists but contains text beginning with
`version https://git-lfs.github.com/spec/v1`, it is a Git LFS pointer rather than
the asset. Some assets use [Git LFS](https://git-lfs.com/); other tasks may work
even when those assets have not been fetched.

Install Git LFS with your package manager, configure it once per user, and fetch
the assets from the checkout root:

```bash
git lfs install
git lfs pull
```

Retry loading the asset after the download succeeds. For a Git dependency, see
[Git LFS setup for external projects](external_projects.md#git-lfs-assets).
[History migration and recovery](../development/migrate-to-lfs.md) is a separate
procedure from fetching assets for ordinary use.

## Rendering errors and headless execution

If a viewer cannot open on a machine without a display, first check whether
the task needs camera observations or video recording.

For state-based tasks without cameras or video, disable rendering:

```bash
uv run agxcave random-agent agxcave/Lift-Cube-Franka-v0 \
  --headless --render-interval 0 --num-episodes 1
```

If this succeeds while the graphical run fails, focus on the rendering setup.
`--headless` hides the viewer but keeps rendering available; adding
`--render-interval 0` disables it. Camera observations and video recording still
require a working rendering environment, including for offscreen runs.
Use `--headless` without `--render-interval 0` for those workflows. See
[headless playback](playback.md#evaluate-without-a-window) and
[video recording](playback.md#record-a-video).

## Conda GLIBCXX_3.4.30 error

An error containing `GLIBCXX_3.4.30 not found` indicates that the loaded C++
runtime does not provide the required symbol version. Check the library path
in the error: this workaround applies when it points to `libstdc++.so.6` inside
your Conda environment on Linux.

The existing AGX Cave workaround is to install the following toolchain in the
active Conda environment:

```bash
conda install -c conda-forge gcc=12.1.0
```

Retry the [AGX import check](#agx-modules-cannot-be-imported) afterward. If the
error names a library outside Conda, investigate that runtime instead of
applying this Conda-specific workaround. For an alternative environment, see
[venv setup](getting_started.md#conda-and-venv).

[All documentation](../README.md)

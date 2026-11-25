# Troubleshooting

## AGX imports and licensing

Source the local AGX Dynamics environment in the shell running AGXCave:

```bash
source /opt/Algoryx/AGX-2.42.3.1/setup_env.bash
agxViewer --version
```

Adjust the path to the installed compatible version. Confirm that `AGX_DIR` is
set, your AGX license is available, and the project's Python version matches the
AGX Python bindings. Sourcing AGX is also required before running simulation tests.

For clone/authentication errors, verify that your SSH key has access to the
repository used in the [installation guide](getting_started.md).

## Git LFS assets

Some assets use [Git LFS](https://git-lfs.com/). Without it, Git may leave pointer
files instead of usable models. Other tasks and assets can still work.

Install Git LFS with your package manager, then configure it once per user:

```bash
git lfs install
```

For an existing checkout, fetch the assets from its root:

```bash
git lfs pull
```

For a Git dependency, see [external projects](external_projects.md#git-lfs-assets).
History migration and recovery instructions are separate from routine setup:
[Git LFS migration](../development/migrate-to-lfs.md).

## Conda and venv

Source AGX first and use the same Python version as its bindings. These examples
assume Python 3.12 and run from the AGXCave repository root.

With Conda:

```bash
conda create -n env_agx python=3.12
conda activate env_agx
python -m pip install -e ".[learn]" --group dev
```

With a Python venv:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[learn]" --group dev
```

The `--group dev` option requires pip 25.1 or newer. In an activated environment,
use `agxcave` instead of `uv run agxcave`.

If Conda reports a `GLIBCXX_3.4.30` error on Linux, the existing workaround is:

```bash
conda install -c conda-forge gcc=12.1.0
```

## Pytest with Python 3.14.4

The incremental garbage collector in Python 3.14.4 can cause pytest failures.
Python 3.14.5 restored the previous collector; see the
[Python release notes](https://docs.python.org/3.14/whatsnew/3.14.html#notable-changes-in-3-14-5).
For an AGX build compatible with Python 3.14, use a newer patch version:

```bash
uv self update
uv python pin 3.14.5
uv sync --extra learn
uv run pytest
```

Keep the Python major/minor version matched to AGX; this workaround is not a
reason to change a working Python 3.12 installation.

## Rendering and learning workflows

Use `--headless --render-interval 0` when evaluating state-based tasks without
graphics. Camera observations and video recording need rendering even when no
window is visible. See [playback](playback.md) for those distinctions.

For dataset and policy setup issues, see the [LeRobot guide](lerobot_ecosystem.md).
For contribution checks, see the [developer guidelines](../development/developer_guidelines.md).

[All documentation](../index.md)

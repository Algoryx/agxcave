# Getting started

Install AGX Cave from a repository checkout and run a bundled policy. If you want
AGX Cave as a dependency of your own project, follow [Use AGX Cave in your own project](external_projects.md).

## Prerequisites

- A licensed AGX Dynamics installation.
  See the [compatibility matrix](../../README.md#agx-dynamics-compatibility) for the recommended version.
- Python **3.12 or newer**, matching the Python bindings in your AGX installation. Check your AGX build with `agxViewer --version`.
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (recommended), Anaconda/miniconda, or Python venv/virtualenv.
- [Git LFS](https://git-lfs.com/) for large files, including the bundled policy.
  Install it before cloning; see [Git LFS troubleshooting](troubleshooting.md#missing-or-unreadable-assets).

The existing setup instructions target Linux, primarily Ubuntu 24.04.
Use an AGX installer and Python build appropriate to your system.

## Install

Source AGX in every shell used to run the simulator. Adjust the installation path:

```bash
source /opt/Algoryx/AGX-2.50.0.0/setup_env.bash
agxViewer --version
```

Clone the repository and enter it:

```bash
git clone git@git.algoryx.se:algoryx/external/xscave/agxcave.git
cd agxcave
```

For an AGX build with Python 3.12 bindings, install the base package with:

```bash
uv sync --python 3.12
```

Choose the matching Python version if your AGX build differs. `uv run` uses the
project environment; separate activation is unnecessary. Alternative environment
setups are documented under [Conda and venv](#conda-and-venv).

### Optional learning dependencies

Base installation supports task execution and bundled SB3 playback. Add only the
learning dependencies needed for your workflow:

| Extra | Install | Needed for |
| --- | --- | --- |
| `sb3` | `uv sync --extra sb3` | SB3 training and logging |
| `lerobot` | `uv sync --extra lerobot` | LeRobot datasets, training, and playback |
| `saferl` | `uv sync --extra saferl` | Safe RL scripts |
| `learn` | `uv sync --extra learn` | All learning integrations |

Extras can be combined: `uv sync --extra sb3 --extra lerobot`.

### Conda and venv

As alternatives to uv, use Conda or Python's venv. Source AGX as described
above and choose the same Python version as its bindings. These examples
assume Python 3.12 and run from the AGX Cave repository root.

With Conda:

```bash
conda create -n env_agx python=3.12
conda activate env_agx
python -m pip install -e ".[learn]" --group dev
```

If importing AGX in your Conda environment reports `GLIBCXX_3.4.30 not found`,
see [troubleshooting](troubleshooting.md#conda-glibcxx_3430-error).

With a Python venv:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[learn]" --group dev
```

These commands install all learning integrations and the development/test tools.
For a base installation, use `python -m pip install -e .`; select extras such as
`.[sb3]` or `.[lerobot]` as needed. The separate `--group dev` option requires
[pip 25.1 or newer](https://pip.pypa.io/en/stable/user_guide/#dependency-groups).
If pip reports an unknown `--group` option, upgrade it in the active environment
with `python -m pip install --upgrade pip` and retry.

In an activated environment, use `agxcave` instead of `uv run agxcave` in the
commands below.

## Verify

```bash
uv run agxcave --help
uv run agxcave list-tasks
```

The help lists commands such as `train`, `play`, and `random-agent`. The task
list should include at least `agxcave/Lift-Cube-Franka-v0`. An import or licensing error
means the AGX setup needs attention; see [troubleshooting](troubleshooting.md).

## Run the first example

From the repository root, play the bundled cube-lifting policy:

```bash
uv run agxcave play sb3 \
  agxcave/Lift-Cube-Franka-v0 \
  pretrained/agxcave/Lift-Cube-Franka-v0/sb3/final_model.zip
```

A viewer should open with a Franka arm and a cube manipulation scene. The policy
controls the arm. Close the viewer to finish; see [playback controls](playback.md#viewer-controls)
for pause and stepping controls.

![Franka arm and cube manipulation scene](../tutorials/robotic_arm/robotic_arm.png)

To verify task execution without a display or pretrained model:

```bash
uv run agxcave random-agent agxcave/Lift-Cube-Franka-v0 \
  --headless --render-interval 0 --num-episodes 1
```

This should finish one episode and exit. Random actions validate the simulation
pipeline; they are not expected to solve the task.

## Next steps

- [Create a task](../tutorials/robotic_arm.md).
- [Explore available tasks](../tasks/catalogue.md).
- [Train with rewards using SB3](stable_baselines3.md).
- [Learn from demonstrations using LeRobot](lerobot.md).
- [Use AGX Cave in your own project](external_projects.md).
- [Look up CLI commands](../reference/cli.md).

[All documentation](../README.md)

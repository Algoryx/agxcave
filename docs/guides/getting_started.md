# Getting started

Install AGXCave from a repository checkout and run a bundled policy. If you want
AGXCave as a dependency of your own project, follow [Use AGXCave in your own project](external_projects.md).

## Prerequisites

- A licensed AGX Dynamics installation. AGXCave 0.1.27 recommends AGX **2.42.3.1**;
  see the [compatibility matrix](../../README.md#agx-compatibility-matrix) for other releases.
- Python **3.12 or newer**, matching the Python bindings in your AGX installation.
  The repository pins Python 3.12; check your AGX build with `agxViewer --version`.
- [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git.
- Access to the AGXCave repository. The clone command below uses SSH access to Algoryx GitLab.
- [Git LFS](https://git-lfs.com/) for LFS-backed assets. Install it before cloning
  if you need those assets; see [Git LFS troubleshooting](troubleshooting.md#git-lfs-assets).

The existing setup instructions target Linux, primarily Ubuntu 22.04 and 24.04.
Use an AGX installer and Python build appropriate to your system.

## Install

Source AGX in every shell used to run the simulator. Adjust the installation path:

```bash
source /opt/Algoryx/AGX-2.42.3.1/setup_env.bash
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
setups are documented under [Conda and venv](troubleshooting.md#conda-and-venv).

### Optional learning dependencies

Base installation supports task execution and bundled SB3 playback. Add only the
learning dependencies needed for your workflow:

| Extra | Install | Needed for |
| --- | --- | --- |
| `sb3` | `uv sync --extra sb3` | SB3 training and logging |
| `lerobot` | `uv sync --extra lerobot` | LeRobot datasets, training, and playback |
| `saferl` | `uv sync --extra saferl` | Safe RL scripts |
| `learn` | `uv sync --extra learn` | All learning integrations and development/tests |

Extras can be combined: `uv sync --extra sb3 --extra lerobot`.

## Verify

```bash
uv run agxcave --help
uv run agxcave list-tasks
```

The help lists commands such as `train`, `play`, and `random-agent`. The task
list should include `agxcave/Lift-Cube-Franka-v0`. An import or licensing error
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
- [Explore available tasks](../tasks/index.md).
- [Train with rewards using SB3](stable_baselines3.md).
- [Learn from demonstrations using LeRobot](lerobot_ecosystem.md).
- [Use AGXCave in your own project](external_projects.md).
- [Look up CLI commands](../reference/cli.md).

[All documentation](../index.md)

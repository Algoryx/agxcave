# Use AGX Cave in your own project

Add AGX Cave as a dependency when your project owns the task code. To experiment
with bundled tasks from an AGX Cave checkout, use [Getting started](getting_started.md).

## Add the dependency

You need a compatible licensed AGX installation, matching Python bindings, and
SSH access to the AGX Cave repository. Source AGX as described in
[Getting started](getting_started.md#install).

In your project's `pyproject.toml`, add a tagged Git dependency:

```toml
[project]
dependencies = [
  "agxcave @ git+ssh://git@git.algoryx.se/algoryx/external/xscave/agxcave.git@0.1.27",
]
```

Select the version appropriate to your AGX installation using the
[compatibility matrix](../../README.md#agx-dynamics-compatibility).
Use `agxcave[sb3]`, `agxcave[lerobot]`, or `agxcave[learn]` to request learning
extras. Choose a tag or commit for reproducibility; use `main` when intentionally
following development changes.

Install and verify from your project directory:

```bash
uv sync
uv run agxcave --help
uv run agxcave list-tasks
```

The task list should contain AGX Cave's bundled task IDs. To create and register
your own task package, follow the [robotic arm tutorial](../tutorials/robotic_arm.md).

## Git LFS assets

If you need LFS-backed assets, install Git LFS and enable it for the Git dependency:

```bash
UV_GIT_LFS=true uv sync
```

Alternatively, declare the source explicitly:

```toml
[project]
dependencies = ["agxcave[learn]"]

[tool.uv.sources]
agxcave = {
  git = "ssh://git@git.algoryx.se/algoryx/external/xscave/agxcave.git",
  tag = "0.1.27",
  lfs = true,
}
```

## Paths outside an AGX Cave checkout

Run your project's task-registration code through its installed package; do not
rely on the current working directory being the AGX Cave source tree.
Repository commands that use `scripts/`, `training_configs/`, or `pretrained/`
paths assume a checkout. The CLI itself is installed with AGX Cave.

Packaged documentation is installed under `share/agxcave/docs` in the environment's
installation data directory. Bundled policies are under `share/agxcave/pretrained`.
Find that data directory with:

```bash
uv run python -c "import sysconfig; print(sysconfig.get_path('data'))"
```

For a typical uv environment, the Franka policy path is
`.venv/share/agxcave/pretrained/agxcave/Lift-Cube-Franka-v0/sb3/final_model.zip`.
Use the actual installation data directory on your platform. Keep the matching
normalization file beside the model. Portable `agxcave://` asset paths in saved
SB3 configurations resolve against the installed package; external user assets
retain their own paths.

Continue with [SB3 training](stable_baselines3.md), [LeRobot workflows](lerobot.md),
or [configuration overrides](configuration.md).

[All documentation](../README.md)

# Part 1: Project setup

[Back to tutorial overview](../robotic_arm.md)

**Next:** [`SceneCfg`](02_scene_cfg.md)

Use `create-agxcave-project` to generate a standalone AGXCave project with its own
Python package, Gymnasium task registration, environment config template, and
SB3 PPO training config.

## Create a Project With the Wizard

Run the wizard using the command for your Python environment.

### 1a) Start the wizard with uv

From the agxcave project directory:
```bash
uv run create-agxcave-project
```

or from anywhere:
```bash
uvx --from "git+ssh://git@git.algoryx.se/algoryx/external/xscave/agxcave.git" create-agxcave-project
```

### 1b) Start the wizard from a Conda environment

```bash
conda activate env_agx
create-agxcave-project
```

### 1c) Start the wizard from a Python venv

```bash
source .venv/bin/activate
create-agxcave-project
```

The wizard asks for three values.

1. `Project name`

   This becomes the generated project directory and display name. It must be a
   single directory name, not an absolute path or nested path. For example,
   `PandaSandbox` creates a `PandaSandbox/` directory.

2. `Project location`

   This is the parent directory where the project directory will be created. The
   default is the current working directory.

3. `Training algorithm`

   Choose the generated training config:

   - `1` or `sb3-ppo`: create `sb3_ppo_cfg.yaml` and register it with the task.
   - `2` or `none`: create only the environment template.

## Verify the Generated Project

After the wizard finishes, it prints the generated project path, package name,
task ID, training config type, and the first commands to run.

Run the `list-tasks` command and verify that the printed list contains a task named `agxcave/PandaSandbox-Custom-Task-v0`.

### 1a) List tasks with uv

```bash
cd /path/to/PandaSandbox
# Use the same Python version as AGX (check with agxViewer --version)
uv python pin 3.xx
uv sync
uv run agxcave list-tasks
```

### 1b) List tasks from a Conda environment

```bash
cd /path/to/PandaSandbox
# Use the same Python version as AGX (check with agxViewer --version)
conda create -n pandasandbox python=3.xx
conda activate pandasandbox
pip install -e .
agxcave list-tasks
```

### 1c) List tasks from a Python venv

```bash
cd /path/to/PandaSandbox
# Use the same Python version as AGX (check with agxViewer --version)
python3.xx -m venv .venv
source .venv/bin/activate
pip install -e .
agxcave list-tasks
```

## Generated Files

For a project named `PandaSandbox` with task name `Custom-Task`, the generator
creates a layout like this:

```text
PandaSandbox/
|-- README.md
|-- pyproject.toml
`-- pandasandbox/
    |-- mdp/
    |   |-- __init__.py
    |   |-- observations.py
    |   |-- rewards.py
    |   `-- terminations.py
    |-- __init__.py
    |-- custom_task_cfg.py
    `-- sb3_ppo_cfg.yaml
```

The exact package and config file names depend on `--package-name` and
`--task-name`.

The task should appear in the task list. The generated environment config is
still a placeholder, so running or training the task will fail until you
implement the config template.

## `pyproject.toml`

Check the generated AGXCave dependency:

```toml
dependencies = [
  "agxcave[learn] @ git+ssh://git@git.algoryx.se/algoryx/external/xscave/agxcave.git@main",
]
```

Use a branch, tag, or commit that your project should depend on. If you generated
an SB3 config, keep the package data section so the YAML file is included:

```toml
[tool.setuptools.package-data]
"excavator_sandbox" = ["*.yaml"]
```

## Package `__init__.py`

This file registers the task with Gymnasium:

```python
gym.register(
    id=agxcave_task_id("PandaSandbox-Custom-Task", version=0),
    entry_point="agxcave.agxenvs:ManagerBasedEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{CONFIG_BASE}.custom_task_cfg:CustomTaskEnvCfg",
        "sb3_ppo_cfg_entry_point": f"{CONFIG_BASE}:sb3_ppo_cfg.yaml",
        "teleoperation_cfg_entry_point": "agxcave.agxtasks.excavator.teleoperation_cfg",
    },
)
```

Keep `env_cfg_entry_point` aligned with the generated config module and class.
If you add more task variants, register each variant here with a unique env ID.

## Implement the Template

Most project-specific work happens in the generated environment config file,
for example `pandasandbox/custom_task_cfg.py`. The file is a scaffold for a
`ManagerBasedEnvCfg`. Each tutorial page maps to one or more classes in that
template.

---

**Next:** [`SceneCfg`](02_scene_cfg.md)

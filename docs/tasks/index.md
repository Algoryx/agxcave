# Task catalogue

These pages describe representative bundled tasks. Use `uv run agxcave list-tasks`
for the full registered list, including variants. Complete [Getting started](../guides/getting_started.md)
before running the commands, and use the repository root as the working directory.

| Task | Demonstrates | Bundled policy |
| --- | --- | --- |
| [Franka cube lifting](franka_cube_lift.md) | Manipulation and configurable arm/gripper control | SB3 |
| [Unitree H1 locomotion](unitree_h1_locomotion.md) | Velocity tracking and interactive command control | SB3 |
| [Excavator rock capturing](rock_capturing.md) | Heavy-vehicle manipulation on deformable terrain | No policy bundled |

Task pages identify their input/output conventions, required assets, objectives,
and launch commands. A training recipe or pretrained policy applies to its stated
task and conditions; a random-agent launch only checks simulation execution.

[All documentation](../index.md)

```{toctree}
:hidden:
:maxdepth: 2

franka_cube_lift
unitree_h1_locomotion
rock_capturing
```

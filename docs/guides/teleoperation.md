# Control a task with teleoperation

Use teleoperation to test task controls or provide demonstrations. First complete
[Getting started](getting_started.md). Run repository scripts from the repository root.

## Choose a task and input device

The task must register a teleoperation configuration for the selected device.
For the bundled Franka task:

```bash
uv run python scripts/teleoperation_agent.py \
  --task agxcave/Lift-Cube-Franka-v0 --device joystick --num-episodes 3
```

Connect a supported gamepad before launching. The task's configured mappings
control the robot; see [mapping reference](../reference/teleoperation.md) for
button, axis, modifier, and fallback-map behavior. To inspect script options:

```bash
uv run python scripts/teleoperation_agent.py --help
```

To capture video, add `--video`. For policy-controlled velocity commands rather
than direct robot actions, see [H1 interactive playback](../tasks/unitree_h1_locomotion.md#interactive-velocity-command-play).

## Collect demonstrations

Use the [LeRobot collection workflow](lerobot_ecosystem.md#collect-demonstrations)
when recording training data. Ordinary teleoperation and policy playback differ
in which configuration profiles they apply; see [workflow boundaries](../reference/playback_settings.md#workflow-boundaries).

## Add controls to a task

Define mappings against the task's named actions, add the configuration to its
registration, and verify controls before collection. The
[teleoperation reference](../reference/teleoperation.md#teleoperation-config-example)
contains the configuration and registration example.

[All documentation](../index.md)

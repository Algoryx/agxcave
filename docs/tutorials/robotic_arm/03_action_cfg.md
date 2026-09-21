# Part 3: `ActionCfg`

[Back to tutorial overview](../robotic_arm.md)

**Previous:** [`SceneCfg`](02_scene_cfg.md)

**Next:** [`CommandsCfg`](04_commands_cfg.md)

This step defines the robot actions. The robot arm will be modeled as a joint
action, while the fingers will be modeled as a binary action (on/off).

## Define the Actions

Add the following after the imports:

```python
from agxcave.agxenvs.mdp.actions.actions_cfg import (
    JointPositionActionCfg,
    BinaryJointPositionActionCfg,
)

FRANKA_ARM_JOINTS = (
    "panda_joint1",
    "panda_joint2",
    "panda_joint3",
    "panda_joint4",
    "panda_joint5",
    "panda_joint6",
    "panda_joint7",
)

FRANKA_ARM_DEFAULTS = {
    joint_name: FRANKA_PANDA_CFG.init_state.joint_pos[joint_name]
    for joint_name in FRANKA_ARM_JOINTS
}
```

Add the following to `ActionCfg`:

```python
    arm_action = JointPositionActionCfg(
        asset_name="robot",
        joint_names=FRANKA_ARM_JOINTS,
        scale=0.5,
        offset=FRANKA_ARM_DEFAULTS,
        action_bounds=(-100, 100)
    )

    # Because of the mimic controller, we only need one finger
    gripper_action = BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=("panda_finger_joint1",),
        open_command={"panda_finger_joint1": 0.04},
        close_command={"panda_finger_joint1": 0.0},
    )
```

`action_bounds` defines the policy action range exposed through
`env.action_space`. A single `(low, high)` pair applies to every joint in the
term. To use different bounds per joint, pass a dictionary keyed by joint
name; omitted joints use the default `(-2.0, 2.0)` bounds. Some RL libraries
use these bounds when producing actions, for example stable-baselines3 clips
predicted Box actions to `action_space.low/high` in its default non-squashed
policy path, while other libraries or custom callers may not. `scale` and `offset`
still map policy actions to joint targets, while `clip` can be used to clamp the
processed target commands.

**Note:** Changing `scale`/`offset` is not equivalent to changing `action_bounds`: for a
Gaussian policy, scaling the action before applying it to the robot changes the
effective command variance, and offset shifts the command mean, so they affect
exploration in target-command space.

If you run the random-agent command again, you can see the robot move around. It
will still not be able to learn because there is no reward function.

```bash
uv run agxcave random-agent agxcave/PandaSandbox-Custom-Task-v0 --num-episodes 3
```

---

**Next:** [`CommandsCfg`](04_commands_cfg.md)

# Franka cube lifting

Lift a cube with a Franka Panda arm and move it toward the commanded target.
The task demonstrates joint-space control, grasp contact, randomized object resets,
and manager-based rewards.

![Franka arm and cube scene](../tutorials/robotic_arm/robotic_arm.png)

| Property | Value |
| --- | --- |
| Task ID | `agxcave/Lift-Cube-Franka-v0` |
| Robot and scene | Franka Panda, table, and cube |
| Requirements | Compatible licensed AGX; bundled asset resources; no separate task dataset |
| Actions | Seven arm joint-position targets and a binary gripper command |
| Observations | Relative joint positions/velocities, cube position, target position, and previous action |
| Learning | Registered SB3 PPO config; dense reaching, lifting and goal-tracking rewards |
| Episode end | Cube drops below the configured threshold, or 250-step timeout |
| Pretrained policy | `pretrained/agxcave/Lift-Cube-Franka-v0/sb3/final_model.zip` |

## Play

```bash
uv run agxcave play sb3 \
  agxcave/Lift-Cube-Franka-v0 \
  pretrained/agxcave/Lift-Cube-Franka-v0/sb3/final_model.zip
```

Expect the policy to control the arm in the cube-lifting scene. Evaluate lifting
and target tracking separately from merely reaching the time limit: this task
uses reward terms rather than an explicit success termination.

## Train and extend

```bash
uv run agxcave train agxcave/Lift-Cube-Franka-v0 --headless --num-envs 4 --device cpu
```

Install the `sb3` extra first. See the [SB3 guide](../guides/stable_baselines3.md)
for output paths and policy settings. The [arm tutorial](../tutorials/robotic_arm.md)
walks through building a separate task.

The [shared lift configuration](https://git.algoryx.se/algoryx/external/xscave/agxcave/-/blob/main/agxcave/agxtasks/manipulation/lift/lift_env_cfg.py)
owns observations, rewards and termination settings. The
[Franka configuration](https://git.algoryx.se/algoryx/external/xscave/agxcave/-/blob/main/agxcave/agxtasks/manipulation/lift/config/franka/joint_position_env_cfg.py)
selects the robot and arm/gripper actions.

[Task catalogue](index.md)

# Part 4: `CommandsCfg`

[Back to tutorial overview](../robotic_arm.md)

**Previous:** [`ActionCfg`](03_action_cfg.md)

**Next:** [`ObservationCfg`](05_observations_cfg.md)

Commands can be used to send instructions to the agent. In this step, we add a
command to set a goal for where to move the cube.

In this tutorial there is only one command at the beginning of each episode,
but it's possible to execute multiple commands during an episode.

## Define the Goal Command

Add the following to `CommandsCfg`:

```python
    object_goal = UniformPositionCommandCfg(
        frame_name=f"{FRANKA_PANDA_CFG.plx_cfg.model_name}.{FRANKA_PANDA_CFG.ee_frame_name}",
        resampling_time_range=(
            5.0,
            5.0,
        ),  # Match Isaac Lab: one goal per 5-second episode
        debug_vis=True,
        reached_threshold=0.04,  # Considered "success" if the cube gets within 4 cm
        # Isaac uses position in robot base, and we use the world.
        # However, for the panda with base frame aligned with the world this does not matter.
        position_range={
            "x": (0.40, 0.60),
            "y": (-0.25, 0.25),
            "z": (0.25, 0.50),
        },
    )
```

You can test the command by running the random agent. A marker should appear at
the sampled goal position and move to a new sample every 5 seconds.

```bash
uv run agxcave random-agent agxcave/PandaSandbox-Custom-Task-v0 --num-episodes 3
```

---

**Next:** [`ObservationCfg`](05_observations_cfg.md)

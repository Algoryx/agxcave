# Part 8: `CurriculumCfg`

[Back to tutorial overview](../robotic_arm.md)

**Previous:** [`TerminationCfg`](07_termination_cfg.md)

**Next:** [Training and play](09_training_play.md)

Curriculum terms change task parameters during training. During early bring-up,
it is fine to remove the curriculum section or set `curriculums = None` in the
top-level config until the base task works.

## Configure the Curriculum

Note that the `mdp.modify_reward_weight` function is already provided by AGX Cave. There are a lot of predefined functions in the `mdp` package that can be used.

Add this to `CurriculumCfg`:

```python
    action_rate_weight = CurriculumTermCfg(
        func=mdp.modify_reward_weight,
        params={
            "term_name": "action_rate",
            "weight": -1e-1,
            "num_steps": 921_600,
        },
    )

    joint_vel_penalty_weight = CurriculumTermCfg(
        func=mdp.modify_reward_weight,
        params={
            "term_name": "joint_vel_penalty",
            "weight": -1e-1,
            "num_steps": 921_600,
        },
    )
```

---

**Next:** [Training and play](09_training_play.md)

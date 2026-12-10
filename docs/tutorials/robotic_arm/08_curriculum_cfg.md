# Part 8: `CurriculumCfg`

[Back to tutorial overview](../robotic_arm.md)

**Previous:** [`TerminationCfg`](07_termination_cfg.md)

**Next:** [Training and play](09_training_play.md)

Curriculum terms change task parameters during training. During early bring-up,
it is fine to remove the curriculum section or set `curriculums = None` in the
top-level config until the base task works.

## Configure the Curriculum

The `mdp.modify_reward_weight` term class is already provided by AGX Cave. There are a lot of predefined terms in the `mdp` package that can be used.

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

## Return Values and Metrics

Each curriculum is called as `func(env, **params)`. It changes the environment
inside that call; its return value supplies optional metrics for monitoring.
The return contract is `dict[str, float] | None`: metric names mapped to plain
floats, such as `{"difficulty": 0.5}`, or `None` when there are no metrics.

Terms convert tensor or NumPy values themselves before returning. For example,
if a term calculates a single-element tensor called `success_rate`, it can return:

```python
return {"success_rate": float(success_rate.item())}
```

The manager treats `None` as an empty dictionary and copies returned dictionaries
during `compute()`. Later changes to the returned dictionary do not change the
stored metrics. The manager does not convert scalar or tensor results.

For a term named `progress`, `reset()` reports `{"difficulty": 0.5}` under
`Curriculum/progress/difficulty`. `None` and empty dictionaries produce no logged
metrics. Class-based terms still receive their reset callbacks.

`get_active_iterable_terms()` provides the last computed numbers for display,
using dictionary insertion order for named metrics. It omits terms without
metrics, including before the first compute. Neither display nor reset runs the
curricula again; reset retains the last computed metrics.

`get_term(name)` retrieves the registered function or instantiated term object,
not its last returned metrics. Class-based objects are the same instances used
by compute and reset.

The provided `modify_reward_weight` term returns `{"weight": current_weight}`.
For example, its `action_rate_weight` configuration above logs
`Curriculum/action_rate_weight/weight`.

---

**Next:** [Training and play](09_training_play.md)

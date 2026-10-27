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
Supported results are:

- A real number, such as `0.5`.
- A real PyTorch tensor containing exactly one element, such as
  `torch.tensor(0.5)` or `torch.tensor([0.5])`.
- A dictionary (or another mapping) from string metric names to either kind of
  scalar, such as `{"difficulty": 0.5, "success_rate": torch.tensor(0.9)}`.
- `None`, when no metric needs to be reported.

The manager converts metrics to plain floats during `compute()`, recording their
values at that time. Later changes to a returned tensor do not change the stored
metrics. Empty or multi-element tensors, complex values, nested mappings, and
non-string metric keys raise an error identifying the curriculum or metric.

For a term named `progress`, `reset()` reports a single value under
`Curriculum/progress`. A dictionary result such as `{"difficulty": 0.5}` is
reported under `Curriculum/progress/difficulty`. `None` and empty mappings produce
no logged metrics. Stateful terms still receive their reset callbacks.

`get_active_iterable_terms()` provides the last computed numbers for display,
using dictionary insertion order for named metrics. It omits terms whose result
is `None` and returns an empty value sequence for empty mappings. Neither display
nor reset runs the curricula again; reset retains the last computed metrics.

`get_term(name)` retrieves the registered function or instantiated term object,
not its last returned metrics. Stateful objects are the same instances used by
compute and reset.

---

**Next:** [Training and play](09_training_play.md)

# Part 7: `TerminationCfg`

[Back to tutorial overview](../robotic_arm.md)

**Previous:** [`RewardCfg`](06_rewards_cfg.md)

**Next:** [`CurriculumCfg`](08_curriculum_cfg.md)

This step defines when an episode ends.

## Add Termination Functions

Add the following to `terminations.py`.

```python
import agx
import torch
from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.assets import Articulation, RigidBody


def object_dropping(
    env: ManagerBasedEnv,
    minimum_height: float = -0.05,
    object_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
) -> torch.Tensor:
    """Terminate the episode if the object falls off the table (below minimum height)."""
    cube: RigidBody = env.scene.rigid_bodies[object_cfg.name]
    cube_z = cube.body.getPosition().z()

    # True if dropped
    dropped = cube_z < minimum_height
    return torch.tensor([dropped], dtype=torch.bool, device=env.device)


def time_out(env: ManagerBasedEnv, limit: int) -> torch.Tensor:
    is_timeout = env.step_count >= limit
    return torch.tensor([is_timeout], dtype=torch.bool, device=env.device)
```

Use `time_out=True` for episode truncation, such as a step limit. Use
`time_out=False` for task failure or safety termination, such as falling over,
leaving the workspace, or penetrating terrain too deeply.

## Configure Terminations

We will add a termination condition for dropping the object below the table. In this case the `time_out` flag is set to false, meaning the episode terminated prematurely.

The environment increments `step_count` before checking terminations. With a
limit of 250, the timeout truncates the episode on the 250th action step.

Add this to `TerminationCfg`:

```python
    object_dropping = TerminationTermCfg(
        func=mdp.object_dropping,
        time_out=False,
        params={"minimum_height": -0.05, "object_cfg": SceneEntityCfg("cube")},
    )

    max_steps = TerminationTermCfg(
        func=mdp.time_out,
        time_out=True,
        params={"limit": 250},
    )
```

---

**Next:** [`CurriculumCfg`](08_curriculum_cfg.md)

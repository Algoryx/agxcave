# Part 5: `ObservationCfg`

[Back to tutorial overview](../robotic_arm.md)

**Previous:** [`CommandsCfg`](04_commands_cfg.md)

**Next:** [`RewardCfg`](06_rewards_cfg.md)

This step defines what the policy receives from the environment.

## Add the Observation Function

We will add observations for joint state, joint velocity, position of the cube and position of the goal.

Add this to `observations.py`:

```python
import agx
import torch
from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.assets import Articulation, RigidBody


def object_position_in_robot_root_frame(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg(name="cube"),
) -> torch.Tensor:
    """The position of the cube relative to the robot's base frame."""
    robot: Articulation = env.scene.articulations[robot_cfg.name]
    cube: RigidBody = env.scene.rigid_bodies[object_cfg.name]

    # Get world position of the cube
    cube_pos_w = cube.body.getPosition()

    # Safest way to get the base in AGX if not explicitly defined in the wrapper
    base_body = robot.ref_body
    cube_pos_local = base_body.getFrame().transformPointToLocal(cube_pos_w)

    return torch.tensor(
        [cube_pos_local.x(), cube_pos_local.y(), cube_pos_local.z()],
        dtype=torch.float32,
        device=env.device,
    ).unsqueeze(0)

def goal_position_in_robot_root_frame(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    command_name: str = "object_goal",
) -> torch.Tensor:
    """The position of the current goal relative to the robot's base frame."""
    robot: Articulation = env.scene.articulations[robot_cfg.name]

    command = env.command_manager.get_command(command_name).float()

    # Convert PyTorch tensor to AGX Vec3 safely
    goal_agx = agx.Vec3(*command.tolist())

    base_body = robot.ref_body
    goal_pos_local = base_body.getFrame().transformPointToLocal(goal_agx)

    return torch.tensor(
        [*goal_pos_local],
        dtype=torch.float32,
        device=env.device,
    ).unsqueeze(0)
```

## Configure Policy Observations

Add the following to `ObservationCfg` in `custom_task_cfg.py` (replacing the existing dummy code):

```python
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg

    @configclass
    class PolicyCfg(ObservationGroupCfg):
        # The position of the joints
        joint_pos = ObservationTermCfg(
            func=mdp.joint_pos_rel,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "joint_names": FRANKA_PANDA_CFG.joint_names,
            },
        )
        # The velocity of the joints
        joint_vel = ObservationTermCfg(
            func=mdp.joint_vel_rel,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "joint_names": FRANKA_PANDA_CFG.joint_names,
            },
        )
        # The position of the cube
        object_position = ObservationTermCfg(
            func=mdp.object_position_in_robot_root_frame,
            params={
                "robot_cfg": SceneEntityCfg("robot"),
                "object_cfg": SceneEntityCfg("cube"),
            },
        )
        # The position of the goal
        target_object_position = ObservationTermCfg(
            func=mdp.goal_position_in_robot_root_frame,
            params={
                "robot_cfg": SceneEntityCfg("robot"),
                "command_name": "object_goal",
            },
        )
        actions = ObservationTermCfg(func=mdp.last_action)

        def __post_init__(self):
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
```

---

**Next:** [`RewardCfg`](06_rewards_cfg.md)

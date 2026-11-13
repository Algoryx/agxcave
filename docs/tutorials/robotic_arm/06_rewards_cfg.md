# Part 6: `RewardCfg`

[Back to tutorial overview](../robotic_arm.md)

**Previous:** [`ObservationCfg`](05_observations_cfg.md)

**Next:** [`TerminationCfg`](07_termination_cfg.md)

This step defines scalar terms that guide learning.

## Add Reward Functions

Add the following to `rewards.py`:

```python
import agx
import torch
from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.utils.agx_utils import vec3_to_tensor
from agxcave.agxenvs.assets import Articulation, RigidBody


def object_is_lifted(
    env: ManagerBasedEnv, minimal_height: float, object_cfg: SceneEntityCfg = SceneEntityCfg("cube")
) -> torch.Tensor:
    cube: RigidBody = env.scene.rigid_bodies[object_cfg.name]
    cube_z = cube.body.getPosition().z()

    is_lifted = 1.0 if cube_z > minimal_height else 0.0
    return torch.tensor([is_lifted], dtype=torch.float32, device=env.device)


def object_ee_distance(
    env: ManagerBasedEnv,
    std: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot: Articulation = env.scene.articulations[robot_cfg.name]
    cube: RigidBody = env.scene.rigid_bodies[object_cfg.name]
    ee_pos = robot.get_observer_frame(robot.cfg.ee_frame_name).getPosition()
    cube_pos = cube.body.getPosition()

    ee_pos_t = vec3_to_tensor(ee_pos, env.device)
    cube_pos_t = vec3_to_tensor(cube_pos, env.device)

    distance = torch.norm(cube_pos_t - ee_pos_t)
    reward = 1.0 - torch.tanh(distance / std)

    return reward.unsqueeze(0)


def action_rate_l2(env: ManagerBasedEnv) -> torch.Tensor:
    if hasattr(env, "action_manager"):
        current_action = env.action_manager.action
        prev_action = env.action_manager.prev_action
        penalty = torch.sum(torch.square(current_action - prev_action), dim=-1)
        if penalty.dim() == 0:
            penalty = penalty.unsqueeze(0)
        return penalty
    return torch.tensor([0.0], device=env.device)


def joint_vel_l2(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    joint_names: tuple = (
        "panda_joint1",
        "panda_joint2",
        "panda_joint3",
        "panda_joint4",
        "panda_joint5",
        "panda_joint6",
        "panda_joint7",
    ),
) -> torch.Tensor:
    robot: Articulation = env.scene.articulations[asset_cfg.name]

    # Fetch all velocities using the joint interface dictionary
    vel_dict = robot.joint_interface.velocities(joint_names)
    velocities = [vel_dict[name] for name in joint_names]

    vel_tensor = torch.tensor(velocities, dtype=torch.float32, device=env.device)
    penalty = torch.sum(torch.square(vel_tensor), dim=-1).unsqueeze(0)
    return penalty


def object_goal_distance(
    env: ManagerBasedEnv,
    std: float,
    command_name: str = "object_goal",
    object_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
) -> torch.Tensor:
    """Reward the agent for moving the object to the commanded goal position."""
    cube: RigidBody = env.scene.rigid_bodies[object_cfg.name]

    # 1. Read command goal for this environment
    command = env.command_manager.get_command(command_name).float()
    goal_pos = torch.tensor([*command.tolist()], device=env.device)

    # 2. Read cube position
    cube_pos = vec3_to_tensor(cube.body.getPosition(), env.device)

    # 3. Calculate distance and apply tanh
    distance = torch.norm(goal_pos - cube_pos)
    reward = 1.0 - torch.tanh(distance / std)

    return reward.unsqueeze(0)


def object_goal_tracking_lifted(
    env: ManagerBasedEnv,
    std: float,
    minimal_height: float,
    command_name: str = "object_goal",
    object_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
) -> torch.Tensor:
    """Reward moving the object to the goal, but only if it is currently lifted."""
    cube: RigidBody = env.scene.rigid_bodies[object_cfg.name]

    # 1. Get positions
    command = env.command_manager.get_command(command_name).float()
    goal_pos = torch.tensor([*command.tolist()], device=env.device)

    cube_pos_agx = cube.body.getPosition()
    cube_pos = vec3_to_tensor(cube_pos_agx, env.device)

    # 2. Calculate distance reward
    distance = torch.norm(goal_pos - cube_pos)
    distance_reward = 1.0 - torch.tanh(distance / std)

    # 3. Gating logic: Multiply by 1.0 if lifted, else multiply by 0.0
    is_lifted = 1.0 if cube_pos_agx.z() > minimal_height else 0.0
    final_reward = distance_reward * is_lifted

    return final_reward.unsqueeze(0)
```

## Configure Reward Terms

Add this to `RewardsCfg`:

```python
    reaching_object = RewardTermCfg(
        func=mdp.object_ee_distance,
        weight=1.0,
        params={
            "std": 0.1,
            "robot_cfg": SceneEntityCfg("robot"),
            "object_cfg": SceneEntityCfg("cube"),
        },
    )

    lifting_object = RewardTermCfg(
        func=mdp.object_is_lifted,
        weight=15.0,
        params={"minimal_height": 0.04, "object_cfg": SceneEntityCfg("cube")},
    )

    tracking_goal_coarse = RewardTermCfg(
        func=mdp.object_goal_tracking_lifted,
        weight=16.0,
        params={
            "std": 0.3,
            "minimal_height": 0.04,
            "command_name": "object_goal",
            "object_cfg": SceneEntityCfg("cube"),
        },
    )

    tracking_goal_fine = RewardTermCfg(
        func=mdp.object_goal_tracking_lifted,
        weight=5.0,
        params={
            "std": 0.05,
            "minimal_height": 0.04,
            "command_name": "object_goal",
            "object_cfg": SceneEntityCfg("cube"),
        },
    )

    action_rate = RewardTermCfg(
        func=mdp.action_rate_l2,
        weight=-1.0e-4,  # Weak start
    )

    joint_vel_penalty = RewardTermCfg(
        func=mdp.joint_vel_l2,
        weight=-1.0e-4,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
```

---

**Next:** [`TerminationCfg`](07_termination_cfg.md)

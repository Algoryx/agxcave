import agx
import torch

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.assets import Articulation, RigidBody
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg


def object_position_in_robot_root_frame(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg(name="cube"),
) -> torch.Tensor:
    """The position of the cube relative to the robot's base frame."""
    robot: Articulation = env.scene.assets[robot_cfg.name]
    cube: RigidBody = env.scene.assets[object_cfg.name]

    cube_pos_w = cube.body.getPosition()
    base_body = robot.ref_body
    cube_pos_local = base_body.getFrame().transformPointToLocal(cube_pos_w)

    return torch.tensor(
        [cube_pos_local.x(), cube_pos_local.y(), cube_pos_local.z()],
        dtype=torch.float32,
        device=env.device,
    ).unsqueeze(0)


def object_rotation_in_robot_root_frame(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg(name="cube"),
) -> torch.Tensor:
    """The rotation of the cube relative to the robot's base frame."""
    robot: Articulation = env.scene.assets[robot_cfg.name]
    cube: RigidBody = env.scene.assets[object_cfg.name]

    base_body = robot.ref_body
    cube_rot_w = cube.body.getRotation()
    base_rot_w = base_body.getRotation()

    # cube_rot_b = agx.EulerAngles(base_rot_w.inverse() * cube_rot_w).asVec3()
    cube_rot_b = base_rot_w.inverse() * cube_rot_w

    return torch.tensor(
        [*cube_rot_b],
        dtype=torch.float32,
        device=env.device,
    ).unsqueeze(0)


def goal_position_in_robot_root_frame(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    command_name: str = "object_goal",
) -> torch.Tensor:
    """The position of the current goal relative to the robot's base frame."""
    robot: Articulation = env.scene.assets[robot_cfg.name]

    command = env.command_manager.get_command(command_name).float()
    goal_agx = agx.Vec3(*command.tolist())

    base_body = robot.ref_body
    goal_pos_local = base_body.getFrame().transformPointToLocal(goal_agx)

    return torch.tensor(
        [*goal_pos_local],
        dtype=torch.float32,
        device=env.device,
    ).unsqueeze(0)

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
    robot: Articulation = env.scene.assets[robot_cfg.name]
    cube: RigidBody = env.scene.assets[object_cfg.name]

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
    robot: Articulation = env.scene.assets[robot_cfg.name]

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

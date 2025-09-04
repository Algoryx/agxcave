# Karam Daaboul | daaboul@fzi.de

import torch
import agx
from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg


def target_pos_ee(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
    body_cfg: SceneEntityCfg = SceneEntityCfg(name="target"),
) -> torch.Tensor:

    # TODO: Make the ObserverFrame into a scene.sensor to avoid trying to access attributes
    # that do not exist in AssetBase.
    # Then we can do scene.sensors[sensor_cfg.name]
    # However, for now this works.

    robot = env.scene.assets[robot_cfg.name]
    tool_tip = robot.tool.tool_tip

    body = env.scene.assets[body_cfg.name]
    body_pos_w = body.get_position()

    pos_rel_tool_tip = tool_tip.transformPointToLocal(body_pos_w)

    return torch.tensor(list(pos_rel_tool_tip), device=env.device).unsqueeze(0)


def ee_lin_pos_c(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
) -> torch.Tensor:
    """
    End-effector linear position expressed in the cabin frame.
    Returns [x, y, z] in cabin coordinates.
    """
    robot = env.scene.assets[robot_cfg.name]
    ee_pos_c = robot.imu.transform_point_to_local(robot.tool.tool_tip.getPosition())

    return torch.tensor(ee_pos_c, device=env.device).unsqueeze(0)


def ee_lin_vel_c(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
) -> torch.Tensor:
    """
    End-effector linear velocity expressed in the cabin frame.
    Returns [vx, vy, vz] in cabin coordinates.
    """
    robot = env.scene.assets[robot_cfg.name]
    ee_vel_c = robot.imu.transform_vector_to_local(
        robot.tool.tool_tip.getVelocity()
    )

    return torch.tensor(ee_vel_c, device=env.device).unsqueeze(0)


def target_pos_relative_to_excavator(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
    target_world_pos: list[float] = [0.0, 5.0, 2.0],
) -> torch.Tensor:
    """
    Target position expressed relative to the excavator base frame.
    Takes a world position and transforms it to excavator-relative coordinates.
    Returns [x, y, z] in excavator coordinates.
    
    Args:
        env: The environment instance
        robot_cfg: Configuration for the robot asset
        target_world_pos: Target position in world coordinates [x, y, z]
    """
    robot = env.scene.assets[robot_cfg.name]
    
    # Convert target world position to AGX Vec3
    target_pos_w = agx.Vec3(
        target_world_pos[0], 
        target_world_pos[1], 
        target_world_pos[2]
    )
    
    # Transform world position to excavator-relative coordinates
    target_pos_rel = robot.imu.transform_point_to_local(target_pos_w)
    
    return torch.tensor(target_pos_rel, device=env.device).unsqueeze(0) 
# Karam Daaboul | daaboul@fzi.de

from typing import cast
import torch
import agx
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator import KomatsuExcavator
from agxcave.agxenvs.assets import MeshObject
from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg


def rock_pos_rel_cabin(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
    body_cfg: SceneEntityCfg = SceneEntityCfg(name="stone"),  # Changed from "target"
) -> torch.Tensor:
    """
    Rock position expressed in the cabin frame (consistent with other observations).
    Returns [x, y, z] in cabin coordinates.
    """
    robot = cast(KomatsuExcavator, env.scene.assets[robot_cfg.name])

    body = cast(MeshObject, env.scene.assets[body_cfg.name])
    body_pos_w = body.get_position()

    # Express the position in the robot cabin frame
    pos_rel_cabin = robot.cabin_frame.transformPointToLocal(body_pos_w)

    return torch.tensor((pos_rel_cabin.x(), pos_rel_cabin.y(), pos_rel_cabin.z()), device=env.device).unsqueeze(0)


def ee_lin_pos_c(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
) -> torch.Tensor:
    """
    End-effector linear position expressed in the cabin frame.
    Returns [x, y, z] in cabin coordinates.
    """
    robot = cast(KomatsuExcavator, env.scene.assets[robot_cfg.name])
    ee_pos_c = robot.cabin_frame.transformPointToLocal(robot.get_tip_position())
    return torch.tensor((ee_pos_c.x(), ee_pos_c.y(), ee_pos_c.z()), device=env.device).unsqueeze(0)


def ee_lin_vel_c(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
) -> torch.Tensor:
    """
    End-effector linear velocity expressed in the cabin frame.
    Returns [vx, vy, vz] in cabin coordinates.
    """
    robot = cast(KomatsuExcavator, env.scene.assets[robot_cfg.name])
    ee_vel_c = robot.cabin_frame.transformVectorToLocal(robot.get_tip_velocity())

    return torch.tensor((ee_vel_c.x(), ee_vel_c.y(), ee_vel_c.z()), device=env.device).unsqueeze(0)


def ee_to_target_c(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
    command_name: str = "ee_pose",
) -> torch.Tensor:
    """
    Vector from the end-effector tip to the reach target, expressed in the cabin frame.
    The target position is read from the CommandManager via command_name.
    Returns [dx, dy, dz] in cabin coordinates.
    """
    robot = cast(KomatsuExcavator, env.scene.assets[robot_cfg.name])
    ee_pos_w = robot.get_tip_position()
    target = env.command_manager.get_command(command_name).float()

    target_agx = agx.Vec3(float(target[0]), float(target[1]), float(target[2]))
    ee_agx = agx.Vec3(ee_pos_w.x(), ee_pos_w.y(), ee_pos_w.z())
    delta_w = target_agx - ee_agx

    delta_c = robot.cabin_frame.transformVectorToLocal(delta_w)
    return torch.tensor((delta_c.x(), delta_c.y(), delta_c.z()), device=env.device).unsqueeze(0)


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
    robot = cast(KomatsuExcavator, env.scene.assets[robot_cfg.name])

    # Convert target world position to AGX Vec3
    target_pos_w = agx.Vec3(target_world_pos[0], target_world_pos[1], target_world_pos[2])

    # Transform world position to excavator-relative coordinates
    target_pos_rel = robot.cabin_frame.transformPointToLocal(target_pos_w)

    return torch.tensor((target_pos_rel.x(), target_pos_rel.y(), target_pos_rel.z()), device=env.device).unsqueeze(0)

# Karam Daaboul | daaboul@fzi.de

from typing import cast
import torch
import agx
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator import KomatsuExcavator
from agxcave.agxenvs.assets import MeshObject
from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.utils.agx_math import transform_point_to_local, transform_vector_to_local
from agxcave.agxenvs.utils.agx_utils import vec3_to_tensor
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
    pos_rel_cabin = transform_point_to_local(body_pos_w, robot.get_observer_frame("Body.B1_ObserverBase"))

    return vec3_to_tensor(pos_rel_cabin, env.device).unsqueeze(0)


def ee_lin_pos_c(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
) -> torch.Tensor:
    """
    End-effector linear position expressed in the cabin frame.
    Returns [x, y, z] in cabin coordinates.
    """
    robot = cast(KomatsuExcavator, env.scene.assets[robot_cfg.name])
    ee_pos_c = transform_point_to_local(robot.get_tip_position(), robot.get_observer_frame("Body.B1_ObserverBase"))
    return vec3_to_tensor(ee_pos_c, env.device).unsqueeze(0)


def ee_lin_vel_c(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
) -> torch.Tensor:
    """
    End-effector linear velocity expressed in the cabin frame.
    Returns [vx, vy, vz] in cabin coordinates.
    """
    robot = cast(KomatsuExcavator, env.scene.assets[robot_cfg.name])
    ee_vel_c = transform_vector_to_local(robot.get_tip_velocity(), robot.get_observer_frame("Body.B1_ObserverBase"))

    return vec3_to_tensor(ee_vel_c, env.device).unsqueeze(0)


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
    delta_w = target_agx - ee_pos_w

    delta_c = transform_vector_to_local(delta_w, robot.get_observer_frame("Body.B1_ObserverBase"))
    return vec3_to_tensor(delta_c, env.device).unsqueeze(0)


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
    target_pos_rel = transform_point_to_local(target_pos_w, robot.get_observer_frame("Body.B1_ObserverBase"))

    return vec3_to_tensor(target_pos_rel, env.device).unsqueeze(0)

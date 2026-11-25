from typing import cast

import numpy as np
import torch

from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator import KomatsuExcavator
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.utils.agx_utils import vec3_to_tensor

# Equivalent to the historical bucket cylinder extension threshold of 0.30 m.
BUCKET_CURL_ANGLE_AT_0_30_M_EXTENSION_RAD = -0.6796499


def stone_position_reached(
    env,
    object_cfg: SceneEntityCfg,
    threshold: float = 0.5,
    target_cfg: SceneEntityCfg = SceneEntityCfg(name="target"),
):
    """Task completion when stone reaches target position."""
    # Get stone (object) position
    stone = env.scene.rigid_bodies[object_cfg.name]
    stone_pos_t = vec3_to_tensor(stone.body.getCmPosition(), env.device)

    target = env.scene.frames[target_cfg.name]
    target_pos_t = vec3_to_tensor(target.get_position(), env.device)

    # Calculate distance to target
    distance = torch.norm(stone_pos_t[1:] - target_pos_t[1:])
    # Task is done if stone is within threshold distance of target
    done = distance < threshold
    return torch.tensor([done], device=env.device)


def ee_position_reached(
    env,
    robot_cfg: SceneEntityCfg,
    command_name: str = "ee_pose",
    threshold: float = 0.3,
) -> torch.Tensor:
    """
    Terminate successfully when the end-effector tip is within `threshold` metres
    of the reach target position (read from the CommandManager via command_name).
    """
    robot = cast(KomatsuExcavator, env.scene.articulations[robot_cfg.name])
    ee_pos = robot.get_tip_position()

    ee_t = torch.tensor([ee_pos.x(), ee_pos.y(), ee_pos.z()], dtype=torch.float32, device=env.device)
    tgt_t = env.command_manager.get_command(command_name).to(env.device).float()

    dist = torch.norm(ee_t - tgt_t)
    reached = bool(dist < threshold)

    if reached:
        env.extras["termination_reason"] = "success"

    return torch.tensor([reached], device=env.device)


def too_deep_termination(env, robot_cfg: SceneEntityCfg, depth_threshold: float = -1.0) -> torch.Tensor:
    """Terminate episode if bucket goes too deep underground."""
    robot = cast(KomatsuExcavator, env.scene.articulations[robot_cfg.name])
    bucket_pos = robot.get_bucket_position()
    too_deep = bucket_pos.z() < depth_threshold
    if too_deep:
        env.extras["termination_reason"] = "fail"
    return torch.tensor([too_deep], device=env.device)


def stone_x_distance_termination(env, stone_cfg: SceneEntityCfg, x_distance_threshold: float = 2.0) -> torch.Tensor:
    """Terminate episode if stone moves too far away on the x-axis."""
    stone = env.scene.rigid_bodies[stone_cfg.name]
    stone_pos = stone.body.getCmPosition()
    # Check if stone has moved too far from initial x position (0.1)
    x_distance = abs(stone_pos.x() - 0.1)
    return torch.tensor([x_distance > x_distance_threshold], device=env.device)


def full_bucket_termination(
    env,
    robot_cfg: SceneEntityCfg,
    fill_threshold: float = 0.5,
    height_threshold: float = 2.0,
    terminal_bucket_height_range=(1.4, 2.0),
    terminal_fill_ratio_range=(0.25, 0.5),
    speed_target=None,
    speed_threshold=None,
    speed_threshold_range=None,
    angle_target=None,
    angle_threshold=None,
    angle_threshold_range=None,
    bucket_curl_angle_threshold: float = BUCKET_CURL_ANGLE_AT_0_30_M_EXTENSION_RAD,
):
    """T1: Full bucket"""
    if terminal_bucket_height_range is not None:
        height_threshold = np.interp(env.difficulty, [0, 1], terminal_bucket_height_range)

    if terminal_fill_ratio_range is not None:
        fill_threshold = np.interp(env.difficulty, [0, 1], terminal_fill_ratio_range)

    if speed_threshold_range is not None:
        speed_threshold = np.interp(env.difficulty, [0, 1], speed_threshold_range)

    if angle_threshold_range is not None:
        angle_threshold = np.interp(env.difficulty, [0, 1], angle_threshold_range)

    # Get robot
    robot = cast(KomatsuExcavator, env.scene.articulations[robot_cfg.name])
    shovel = env.scene.terrain.terrain.getShovels()[0]

    # I: Full enough
    shovel_fraction = shovel.getDeadLoadFraction()
    condition_1 = shovel_fraction > fill_threshold

    # II: Close enough

    # III: Bucket edge high enough
    bucket_pos = robot.get_bucket_position()
    condition_3 = bucket_pos.z() - robot.get_elevation() > height_threshold

    # IV: Closed enough
    # Vet inte exakt hur stängd som de menar i artikeln.
    # Tog ett värde som såg rimligt och enkelt ut.
    bucket_curl_angle = robot.get_bucket_curl()
    condition_4 = bucket_curl_angle < bucket_curl_angle_threshold

    condition_5 = True
    if speed_target is not None and speed_threshold is not None:
        bucket_speed = robot.get_bucket_velocity().length()
        condition_5 = bucket_speed <= speed_target + speed_threshold

    condition_6 = True
    if angle_target is not None and angle_threshold is not None:
        angle_deg = robot.get_bucket_carry_angle_deg()
        condition_6 = abs(angle_deg - angle_target) <= angle_threshold

    # Calculate combined measure
    full_bucket = float((condition_1 and condition_3 and condition_4 and condition_5 and condition_6))

    if full_bucket:
        env.extras["termination_reason"] = "success"

    return torch.tensor(full_bucket, device=env.device)


def partially_filled_bucket_termination(
    env,
    robot_cfg: SceneEntityCfg,
    fill_threshold: float = 0.5,
    height_threshold: float = 2.0,
    terminal_bucket_height_range=(1.4, 2.0),
    terminal_fill_ratio_range=(0.25, 0.5),
    pullup_zone_width=1.0,
    bucket_curl_angle_threshold: float = BUCKET_CURL_ANGLE_AT_0_30_M_EXTENSION_RAD,
):
    """T2: Partially filled bucket"""
    if terminal_bucket_height_range is not None:
        height_threshold = np.interp(env.difficulty, [0, 1], terminal_bucket_height_range)

    if terminal_fill_ratio_range is not None:
        fill_threshold = np.interp(env.difficulty, [0, 1], terminal_fill_ratio_range)

    # Get robot
    robot = cast(KomatsuExcavator, env.scene.articulations[robot_cfg.name])
    shovel = env.scene.terrain.terrain.getShovels()[0]

    # I: Full enough
    shovel_fraction = shovel.getDeadLoadFraction()
    condition_1 = shovel_fraction > fill_threshold

    # II: Close enough
    base_position = robot.cabin_frame.getPosition()
    distance_to_base = (robot.get_bucket_position() - base_position).length()
    PD = 3  # lite mer än minsta avståndet
    condition_2 = distance_to_base < PD + pullup_zone_width

    # III: Bucket edge high enough
    bucket_pos = robot.get_bucket_position()
    condition_3 = bucket_pos.z() - robot.get_elevation() > height_threshold

    # IV: Closed enough
    # Vet inte exakt hur stängd som de menar i artikeln.
    # Tog ett värde som såg rimligt och enkelt ut.
    bucket_curl_angle = robot.get_bucket_curl()
    condition_4 = bucket_curl_angle < bucket_curl_angle_threshold

    # extra condition, any content in shovel
    condition_6 = shovel_fraction > 0.01

    # Calculate combined measure
    partially_full_bucket = float((not condition_1 and condition_2 and condition_3 and condition_4 and condition_6))

    if partially_full_bucket:
        env.extras["termination_reason"] = "success"

    return torch.tensor(partially_full_bucket, device=env.device)


def time_out(env, limit: int):
    # env.step_count you track in your ManagerBasedEnv
    timed_out = env.step_count >= limit

    if timed_out:
        env.extras["termination_reason"] = "fail"

    return torch.tensor([timed_out], device=env.device)


def bucket_velocity_termination(
    env,
    robot_cfg: SceneEntityCfg,
    threshold=0.75,
):
    """T3: Bucket velocity"""
    # Get robot
    robot = cast(KomatsuExcavator, env.scene.articulations[robot_cfg.name])

    velocity = robot.get_bucket_velocity()
    speed = velocity.length()

    # Possibly scale threshold using difficulty
    if isinstance(threshold, (list, tuple, np.ndarray)):
        threshold = float(np.interp(env.difficulty, [0, 1], threshold))

    too_fast = speed > threshold

    if too_fast:
        env.extras["termination_reason"] = "fail"

    return torch.tensor([too_fast], device=env.device)


def base_motion_termination(
    env,
    robot_cfg: SceneEntityCfg,
    threshold=0.2,
):
    """T5: Base motion"""

    # Get robot
    robot = cast(KomatsuExcavator, env.scene.articulations[robot_cfg.name])

    velocity = robot.cabin_frame.getVelocity()
    speed = velocity.length()

    too_fast = speed > threshold

    if too_fast:
        env.extras["termination_reason"] = "fail"

    return torch.tensor([too_fast], device=env.device)


def bucket_height_above_soil_termination(
    env,
    robot_cfg: SceneEntityCfg,
    threshold=2.5,
):
    """T9: Bucket height above soil"""
    robot = cast(KomatsuExcavator, env.scene.articulations[robot_cfg.name])
    position = robot.get_bucket_position()

    shovel = env.scene.terrain.terrain.getShovels()[0]
    shovel_fraction = shovel.getDeadLoadFraction()

    too_hight_and_empty = position.z() - robot.get_elevation() > threshold and shovel_fraction < 0.01

    return torch.tensor([too_hight_and_empty], device=env.device)


def max_depth_termination(
    env,
    robot_cfg: SceneEntityCfg,
    threshold: float | str = -0.5,
):
    """T6: Max depth"""

    if isinstance(threshold, str):
        try:
            attr_value = getattr(env, threshold, None)
        except AttributeError as e:
            raise AttributeError(f"env has no attribute {threshold}") from e
        if not isinstance(attr_value, (int, float)):
            raise TypeError(f"env.{threshold} must be a number, got {type(attr_value).__name__}")
        threshold = attr_value

    robot = cast(KomatsuExcavator, env.scene.articulations[robot_cfg.name])
    position = robot.get_bucket_position()

    too_deep = position.z() - robot.get_elevation() < threshold

    return torch.tensor([too_deep], device=env.device)


def pullup_distance_termination(
    env,
    robot_cfg: SceneEntityCfg,
):
    """T7: Pullup distance"""
    robot = cast(KomatsuExcavator, env.scene.articulations[robot_cfg.name])

    base_position = robot.cabin_frame.getPosition()
    distance_to_base = (robot.get_bucket_position() - base_position).length()
    PD = 3  # lite mer än minsta avståndet
    too_close_to_base = distance_to_base < PD

    return torch.tensor([too_close_to_base], device=env.device)

# Karam Daaboul | daaboul@fzi.de

from __future__ import annotations

import torch
from typing import Sequence, cast
import torch.nn.functional as F
import numpy as np


from agxPythonModules.utils.environment import simulation

from agxcave.agxenvs.assets import MeshObject
from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator import KomatsuExcavator
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.utils.agx_utils import vec3_to_tensor
from agxcave.agxenvs.utils.openplx import get_agx_name


def rotate_vector_by_quat_xyzw(q_xyzw, v, inverse=False):
    # TODO: Make AGX style instead
    q = torch.empty_like(q_xyzw)
    q[..., 0] = q_xyzw[..., 3]
    q[..., 1:] = q_xyzw[..., :3]
    if inverse:
        q[..., 1:] *= -1  # Conjugate for inverse rotation
    q = F.normalize(q, p=2, dim=-1)
    w = q[..., 0:1]
    qv = q[..., 1:4]
    t = 2.0 * torch.cross(qv, v, dim=-1)
    return v + w * t + torch.cross(qv, t, dim=-1)


def bucket_pointing_reward_torch(bucket_pos, rock_pos, bucket_quat_xyzw, local_axis=None, reward_type="gaussian"):
    """
    bucket_pos, rock_pos: (...,3) tensors (can be (3,) or (B,3))
    bucket_quat_xyzw: (...,4) tensors in [x,y,z,w]
    local_axis: (3,) tensor in bucket local space (default [0,0,1] = +Z for bucket opening)
    returns: (...,) reward (and optionally you can inspect the dot/vecs)
    """
    if local_axis is None:
        # Assuming the bucket's opening points along its local +Z axis. Adjust if necessary.
        local_axis = torch.tensor([0.0, 0.0, 1.0], dtype=bucket_pos.dtype, device=bucket_pos.device)

    # ensure batch dims align if q is batched
    if bucket_quat_xyzw.dim() > 1 and bucket_pos.dim() == 1:
        bucket_pos = bucket_pos.unsqueeze(0).expand(bucket_quat_xyzw.shape[0], -1)
        rock_pos = rock_pos.unsqueeze(0).expand(bucket_quat_xyzw.shape[0], -1)

    v = rock_pos - bucket_pos
    v = F.normalize(v, p=2, dim=-1)

    local_axis_exp = local_axis.expand_as(v)
    a_world = rotate_vector_by_quat_xyzw(bucket_quat_xyzw, local_axis_exp)
    a_world = F.normalize(a_world, dim=-1)

    dot = torch.sum(a_world * v, dim=-1).clamp(-1.0, 1.0)

    if reward_type == "linear":
        reward = (dot + 1.0) * 0.5
    elif reward_type == "threshold":
        reward = torch.clamp(dot, min=0.0)
    elif reward_type == "gaussian":
        # Gaussian reward is high when vectors are aligned (dot product is 1)
        reward = torch.exp(-2.0 * (1.0 - dot))
    else:
        raise ValueError("unknown reward_type")

    return reward


def rock_reach_reward(
    env, robot_cfg: SceneEntityCfg, desired_height: float = 2.0, target_bucket_curl: float = -0.55
) -> torch.Tensor:
    """
    A reward function with a SMOOTH capture score to eliminate instability.
    """
    # Get relevant positions and orientations
    robot = cast(KomatsuExcavator, env.scene.assets[robot_cfg.name])
    tip_pos_agx = robot.get_tip_position()
    tip_rot_agx = robot.get_tip_rotation().asVec4()
    rock_pos_agx = cast(MeshObject, env.scene.assets["stone"]).get_position()
    bucket_curl = torch.tensor(robot.get_bucket_curl(), device=env.device)

    # Convert positions to tensors
    tip_pos = torch.tensor([tip_pos_agx.x(), tip_pos_agx.y(), tip_pos_agx.z()], device=env.device)
    tip_rot_xyzw = torch.tensor([tip_rot_agx.x(), tip_rot_agx.y(), tip_rot_agx.z(), tip_rot_agx.w()], device=env.device)
    rock_pos = torch.tensor([rock_pos_agx.x(), rock_pos_agx.y(), rock_pos_agx.z()], device=env.device)

    # --- 1. SMOOTH CAPTURE SCORE ---
    # Convert rock position to the bucket's local coordinate frame.
    vec_to_rock_world = rock_pos - tip_pos
    vec_to_rock_local = rotate_vector_by_quat_xyzw(tip_rot_xyzw, vec_to_rock_world, inverse=True)

    # 1a. Smooth score for being past the tip (front-to-back)
    smooth_past_tip = 0.5 * (torch.tanh(80 * (vec_to_rock_local[0] - 0.15)) + 1.0)

    # 1b. Smooth score for being at the right height inside the bucket (up-down)
    height_in_bucket_error = torch.abs(vec_to_rock_local[2] - 0.3)  # Target center of 0.1-0.5 window
    smooth_above_floor = torch.exp(-30.0 * height_in_bucket_error**2)

    # 1c. Final capture score is the product of the two
    smooth_capture_score = smooth_past_tip * smooth_above_floor

    # --- 2. DEFINE REWARD COMPONENTS ---

    # 2a. Approach Bonus: A small, independent nudge to guide the agent.
    y_offset = tip_pos[1] - rock_pos[1]
    y_error = torch.abs(y_offset - 0.5)
    approach_bonus = torch.exp(-8.0 * y_error**2)

    # 2b. Curl Reward: Encourages curling the bucket.
    curl_error = torch.abs(bucket_curl - target_bucket_curl)
    curl_reward = torch.exp(-10.0 * curl_error**2)  # Using squared error is more stable

    # 2c. Lift Reward: The ultimate prize.
    rock_height_error = torch.abs(rock_pos[2] - desired_height)
    lift_reward = torch.exp(-2.0 * rock_height_error)

    # --- 3. COMBINING REWARDS WITH THE SMOOTH GATE ---
    # The action rewards are now multiplied by the smooth_capture_score, not a boolean.

    total_reward = (
        # A tiny nudge to get started.
        0.1 * approach_bonus
        +
        # A large reward for curling, which smoothly activates as the rock is captured.
        4.0 * curl_reward * smooth_capture_score
        +
        # The biggest reward for lifting, which also smoothly activates.
        8.0 * lift_reward * smooth_capture_score
    )

    # Log values for debugging
    env.extras["smooth_capture_score"] = float(smooth_capture_score)
    env.extras["gated_lift_reward"] = float(lift_reward * smooth_capture_score)
    env.extras["gated_curl_reward"] = float(curl_reward * smooth_capture_score)
    env.extras["bucket_curl"] = float(bucket_curl)
    env.extras["rock_local_y"] = float(vec_to_rock_local[0])  # Assuming [0] is Y
    env.extras["rock_local_z"] = float(vec_to_rock_local[2])  # Assuming [2] is Z

    return total_reward


# ─────────────────── SIMPLE BEHAVIORAL REWARDS ─────────────────── #


def smooth_control_reward(env):
    """
    Smooth movement reward.
    """
    if not hasattr(env.action_manager, "prev_action"):
        env.action_manager.prev_action = env.action_manager.action.clone()
        return torch.tensor(0.0, device=env.device, dtype=torch.float32)

    current_actions = env.action_manager.action
    action_change = torch.norm(current_actions - env.action_manager.prev_action)
    # Smooth reward: encourage small, consistent changes
    smooth_reward = torch.exp(-3.0 * action_change)
    return smooth_reward


def ee_position_error(
    env,
    robot_cfg: SceneEntityCfg,
    command_name: str = "ee_pose",
) -> torch.Tensor:
    """Returns the raw L2 distance between the end-effector and the target.
    Use with a negative weight so the agent is always penalized for distance.
    """
    robot = cast(KomatsuExcavator, env.scene.assets[robot_cfg.name])
    ee_pos = robot.get_tip_position()
    ee_t = torch.tensor([ee_pos.x(), ee_pos.y(), ee_pos.z()], dtype=torch.float32, device=env.device)
    tgt_t = env.command_manager.get_command(command_name).to(env.device).float()
    return torch.norm(ee_t - tgt_t)


def ee_position_tracking_reward(
    env,
    robot_cfg: SceneEntityCfg,
    command_name: str = "ee_pose",
    std: float = 0.5,
) -> torch.Tensor:
    """
    Reward for moving the end-effector close to a target position.
    Returns exp(-dist / std), which is 1.0 at the target and decays smoothly.
    Target is read from the CommandManager via command_name.
    """
    robot = cast(KomatsuExcavator, env.scene.assets[robot_cfg.name])
    ee_pos = robot.get_tip_position()

    ee_t = torch.tensor([ee_pos.x(), ee_pos.y(), ee_pos.z()], dtype=torch.float32, device=env.device)
    tgt_t = env.command_manager.get_command(command_name).to(env.device).float()

    dist = torch.norm(ee_t - tgt_t)
    reward = torch.exp(-dist / std)

    env.extras["ee_dist_to_target"] = float(dist)
    env.extras["ee_position_tracking_reward"] = float(reward)
    return reward


def ee_position_tracking_fine_reward(
    env,
    robot_cfg: SceneEntityCfg,
    command_name: str = "ee_pose",
    std: float = 0.1,
) -> torch.Tensor:
    """
    Fine-grained reward for being very close to the target position.
    Uses a tighter Gaussian (smaller std) to reward precision.
    Target is read from the CommandManager via command_name.
    """
    robot = cast(KomatsuExcavator, env.scene.assets[robot_cfg.name])
    ee_pos = robot.get_tip_position()

    ee_t = torch.tensor([ee_pos.x(), ee_pos.y(), ee_pos.z()], dtype=torch.float32, device=env.device)
    tgt_t = env.command_manager.get_command(command_name).to(env.device).float()

    dist = torch.norm(ee_t - tgt_t)
    return torch.exp(-dist / std)


def too_deep_penalty(env, robot_cfg: SceneEntityCfg, depth_threshold: float = -1.0) -> torch.Tensor:
    """
    Depth penalty with smooth transition instead of binary penalty.
    """
    robot = cast(KomatsuExcavator, env.scene.assets[robot_cfg.name])
    bucket_pos = robot.get_bucket_position()

    if bucket_pos.z() < depth_threshold:
        # Smooth penalty that increases as bucket goes deeper
        depth_excess = torch.tensor(depth_threshold - bucket_pos.z(), device=env.device)
        penalty = torch.exp(2.0 * depth_excess) - 1.0  # Exponentially increasing penalty
        return torch.clamp(penalty, 0.0, 3.0)  # Cap the penalty

    return torch.tensor(0.0, device=env.device)


def chassis_stability_penalty(env, robot_cfg: SceneEntityCfg, min_threshold: float = 0.087) -> torch.Tensor:
    """
    Chassis stability with smooth penalty.
    """
    robot = cast(KomatsuExcavator, env.scene.assets[robot_cfg.name])
    _, pitch, _ = robot.imu.get_ypr()
    pitch = abs(pitch)

    if pitch > min_threshold:
        # Smooth quadratic penalty
        excess_pitch = pitch - min_threshold
        penalty = torch.tensor(2.0 * (excess_pitch / min_threshold) ** 2, device=env.device)  # Quadratic growth
        return torch.clamp(penalty, 0.0, 2.0)

    return torch.tensor(0.0, device=env.device)


def success_bonus(env, bonus: float = 5.0) -> torch.Tensor:
    return torch.tensor(float(bonus if env._condition_terminal_condition_2() else 0.0), device=env.device)  # scalar


def lateral_stone_punishment(
    env,
    stone_cfg: SceneEntityCfg,
    target_y: float = 4.0,
    tolerance: float = 0.5,
    max_height_threshold: float = 0.5,
) -> torch.Tensor:
    """
    Reward function to penalize lateral stone movement when stone is not lifted.
    """
    stone = cast(MeshObject, env.scene.assets[stone_cfg.name])
    stone_pos = vec3_to_tensor(stone.get_position(), env.device)

    # Only apply penalty when stone is not lifted (below threshold height)
    if stone_pos[2] < max_height_threshold:
        lateral_error = torch.abs(stone_pos[1] - target_y)

        # Calculate how far the stone is outside the tolerance zone.
        # This will be 0 if it's inside the zone.
        excess_deviation = torch.clamp(lateral_error - tolerance, min=0.0)

        # The core of the smooth penalty: (deviation / tolerance)^2
        # Normalizing by `tolerance` makes the penalty scale-invariant.
        # The penalty grows quadratically with the excess deviation.
        penalty = (excess_deviation / tolerance) ** 2

        # Clamp the penalty to prevent extreme values from destabilizing training.
        return torch.clamp(penalty, 0.0, 5.0)
    else:
        # No penalty if the stone is successfully lifted.
        return torch.tensor(0.0, device=env.device)


def energy_regularization_penalty(
    env,
    robot_cfg: SceneEntityCfg,
    joint_names: Sequence[str] | None = None,
) -> torch.Tensor:
    """
    Energy regularization penalty based on joint torques/forces.
    Encourages efficient movement by penalizing high energy usage.
    """
    robot = cast(KomatsuExcavator, env.scene.assets[robot_cfg.name])
    assert isinstance(robot, Articulation)

    joint_names = joint_names if joint_names is not None else list(robot.joint_interface.actuated_joints.keys())

    efforts = robot.joint_interface.joint_efforts(joint_names)
    total_energy = torch.tensor(
        sum((effort**2 for effort in efforts.values())),
        device=env.device,
    )
    # Convert to much smaller units and use proper scaling
    avg_energy_normalized = (total_energy / 1e10) / len(joint_names)
    return avg_energy_normalized.clamp(0.0, 2.0)


def bucket_orientation_reward(env, robot_cfg: SceneEntityCfg, joint_configs: dict) -> torch.Tensor:
    """
    Flexible reward function for desired bucket orientation based on joint configurations.

    Args:
        env: The environment
        robot_cfg: Robot configuration
        joint_configs: Dictionary with joint names as keys and desired values as values
                      e.g., {"bucket_rot_motor": 0.0, "bucket_cyl.cyl_motor": -0.55}

    Returns:
        Combined reward for achieving desired joint configurations
    """
    robot = cast(KomatsuExcavator, env.scene.assets[robot_cfg.name])

    total_reward = torch.tensor(0.0, device=env.device)
    num_joints = len(joint_configs)

    for joint_name, desired_value in joint_configs.items():
        try:
            constraint_name = get_agx_name(robot.openplx_result, joint_name)
        except KeyError:
            continue

        c1d = env.sim.getConstraint1DOF(constraint_name)
        if c1d is not None:
            current_value = torch.tensor(c1d.getAngle(), device=env.device)

            # Calculate reward for this joint using exponential decay
            error = torch.abs(current_value - desired_value)
            joint_reward = torch.exp(-10.0 * error**2)
            total_reward += joint_reward

            # Log for debugging
            env.extras[f"{joint_name}_current"] = float(current_value)
            env.extras[f"{joint_name}_reward"] = float(joint_reward)

    # Average the rewards
    if num_joints > 0:
        total_reward = total_reward / num_joints

    env.extras["bucket_orientation_total_reward"] = float(total_reward)

    return total_reward


def full_bucket_reward(
    env,
    termination_term_name="full_bucket",
) -> torch.Tensor:
    """
    Positive termination reward for full or partially full bucket
    T1, T2
    """
    # Only give reward at termination
    if not env.termination_manager.terminated:
        return torch.tensor(0, device=env.device)

    reward = env.termination_manager.get_term(termination_term_name)
    dt = simulation().getTimeStep()

    return torch.tensor(reward / dt, device=env.device)


def partially_filled_bucket_reward(
    env,
    termination_term_name="partially_filled_bucket",
) -> torch.Tensor:
    """
    Positive termination reward for partially full bucket
    T2
    """
    # Only give reward at termination
    if not env.termination_manager.terminated:
        return torch.tensor(0, device=env.device)

    reward = env.termination_manager.get_term(termination_term_name)
    dt = simulation().getTimeStep()

    return torch.tensor(reward / dt, device=env.device)


def slow_down_reward(
    env,
    robot_cfg: SceneEntityCfg,
    terminal_bucket_height_range=(0, 0.8),
    terminal_fill_ratio_range=(0.25, 0.5),
):
    robot = cast(KomatsuExcavator, env.scene.assets[robot_cfg.name])
    bucket_velocity = robot.get_bucket_velocity()
    bucket_speed = bucket_velocity.length()

    try:
        last_bucket_velocity = env.last_bucket_velocity
    except AttributeError:
        env.last_bucket_velocity = bucket_velocity
        return torch.tensor(0, device=env.device)

    if terminal_bucket_height_range is not None:
        height_threshold = np.interp(env.difficulty, [0, 1], terminal_bucket_height_range)

    if terminal_fill_ratio_range is not None:
        fill_threshold = np.interp(env.difficulty, [0, 1], terminal_fill_ratio_range)

    shovel = env.scene.terrain.terrain.getShovels()[0]

    # I: Full enough
    shovel_fraction = shovel.getDeadLoadFraction()
    condition_1 = shovel_fraction > fill_threshold

    # III: Bucket edge high enough
    bucket_pos = robot.get_bucket_position()
    condition_3 = bucket_pos.z() - robot.get_elevation() > height_threshold

    env.last_bucket_velocity = bucket_velocity

    if not (condition_1 and condition_3):
        return torch.tensor(0, device=env.device)

    dt = simulation().getTimeStep()
    last_bucket_speed = last_bucket_velocity.length()
    speed_delta = last_bucket_speed - bucket_speed
    value = speed_delta / dt

    return torch.tensor(value, device=env.device)


def bucket_angle_target_reward(
    env,
    robot_cfg: SceneEntityCfg,
    target_angle_deg: float = 0.0,
    terminal_bucket_height_range=(0, 0.8),
    terminal_fill_ratio_range=(0.25, 0.5),
) -> torch.Tensor:
    robot = cast(KomatsuExcavator, env.scene.assets[robot_cfg.name])

    angle_deg = robot.get_bucket_carry_angle_deg()
    angle_error = angle_deg - target_angle_deg

    try:
        last_bucket_angle_error = env.last_bucket_angle_error
    except AttributeError:
        env.last_bucket_angle_error = angle_error
        return torch.tensor(0, device=env.device)

    if terminal_bucket_height_range is not None:
        height_threshold = np.interp(env.difficulty, [0, 1], terminal_bucket_height_range)

    if terminal_fill_ratio_range is not None:
        fill_threshold = np.interp(env.difficulty, [0, 1], terminal_fill_ratio_range)

    shovel = env.scene.terrain.terrain.getShovels()[0]

    shovel_fraction = shovel.getDeadLoadFraction()
    condition_1 = shovel_fraction > fill_threshold

    bucket_pos = robot.get_bucket_position()
    condition_3 = bucket_pos.z() - robot.get_elevation() > height_threshold

    env.last_bucket_angle_error = angle_error

    if not (condition_1 and condition_3):
        return torch.tensor(0, device=env.device)

    dt = simulation().getTimeStep()
    angle_error_delta = abs(last_bucket_angle_error) - abs(angle_error)
    value = angle_error_delta / dt

    return torch.tensor(value, device=env.device)


def move_down_reward(
    env,
    robot_cfg: SceneEntityCfg,
    pullup_zone_width=1.0,
) -> torch.Tensor:
    """R1"""
    robot = cast(KomatsuExcavator, env.scene.assets[robot_cfg.name])
    shovel = env.scene.terrain.terrain.getShovels()[0]
    dt = simulation().getTimeStep()

    # Close enough
    base_position = robot.imu.get_position()
    distance_to_base = (robot.get_bucket_position() - base_position).length()
    PD = 3  # lite mer än minsta avståndet
    condition_2 = distance_to_base < PD + pullup_zone_width

    bucket_velocity = robot.get_bucket_velocity()
    # Get shovel fraction
    shovel_fraction = shovel.getDeadLoadFraction()

    condition_0 = shovel_fraction < 0.01

    move_down_velocity = bucket_velocity.z() * -1

    if condition_0 and not condition_2:
        return torch.tensor(move_down_velocity * (1 / dt), device=env.device)
    else:
        return torch.tensor(0, device=env.device)


def filling_reward(
    env,
    robot_cfg: SceneEntityCfg,
    fill_threshold: float = 0.5,
) -> torch.Tensor:
    """
    + R2 scooped volume per timestep. 0 if already full, "or close enough to desired pullup distance"(?)

    V_t - V_{t-1}
    """
    robot = env.scene.assets[robot_cfg.name]
    # TODO: Viktor vill att shovel ska vara nåt som man får från robot 100%
    shovel = env.scene.terrain.terrain.getShovels()[0]

    # Get shovel fraction
    shovel_fraction = shovel.getDeadLoadFraction()

    try:
        filling = shovel_fraction - robot.last_shovel_fraction
    except AttributeError:
        filling = shovel_fraction

    # Update last shovel fraction
    robot.last_shovel_fraction = shovel_fraction

    condition_1 = shovel_fraction > fill_threshold

    dt = simulation().getTimeStep()
    if not condition_1:
        return torch.tensor(filling * (1 / dt), device=env.device)
    else:
        return torch.tensor(0, device=env.device)


def bucket_curling_velocity_reward(
    env,
    robot_cfg: SceneEntityCfg,
    fill_ratio_bucket_closing=0.4,
    pullup_zone_width=1.0,
) -> torch.Tensor:
    """
    Per timestep reward for bucket curling velocity if bucket is full,
    or close to full
    """
    robot = cast(KomatsuExcavator, env.scene.assets[robot_cfg.name])
    shovel = env.scene.terrain.terrain.getShovels()[0]
    # Get shovel fraction
    shovel_fraction = shovel.getDeadLoadFraction()

    # Close enough
    base_position = robot.imu.get_position()
    distance_to_base = (robot.get_bucket_position() - base_position).length()

    PD = 3  # lite mer än minsta avståndet
    condition_2 = distance_to_base < PD + pullup_zone_width

    # Full enough
    condition_5 = shovel_fraction > fill_ratio_bucket_closing

    bucket_curl = robot.get_bucket_curl()
    # Closed enough
    # Vet inte exakt hur stängd som de menar i artikeln.
    # Tog ett värde som såg rimligt och enkelt ut.
    condition_4 = bucket_curl > 0

    curling_velocity = robot.get_bucket_curl_velocity()

    dt = simulation().getTimeStep()
    if (condition_2 or condition_5) and not condition_4:
        return torch.tensor(curling_velocity / dt, device=env.device)
    else:
        return torch.tensor(0, device=env.device)


def smooth_action_penalty(
    env,
):
    """
    - R6 derivative of action is penalized
    """
    if not hasattr(env.action_manager, "prev_action"):
        env.action_manager.prev_action = env.action_manager.action.clone()
        return torch.tensor(0.0, device=env.device, dtype=torch.float32)

    current_actions = env.action_manager.action
    action_change = torch.norm(current_actions - env.action_manager.prev_action)

    dt: float = simulation().getTimeStep()  # type: ignore

    return -action_change / dt


def power_reward(
    env,
    robot_cfg: SceneEntityCfg,
    fill_threshold: float = 0.5,
    pullup_zone_width=1.0,
) -> torch.Tensor:
    """
    R3 per-timestep reward for using power
    """
    robot = cast(KomatsuExcavator, env.scene.assets[robot_cfg.name])

    # Get shovel fraction
    shovel = env.scene.terrain.terrain.getShovels()[0]
    shovel_fraction = shovel.getDeadLoadFraction()

    condition_1 = shovel_fraction > fill_threshold

    base_position = robot.imu.get_position()
    distance_to_base = (robot.get_bucket_position() - base_position).length()
    PD = 3  # lite mer än minsta avståndet
    condition_2 = distance_to_base < PD + pullup_zone_width

    # Early return 0 if full or close enough to base
    if condition_1 or condition_2:
        return torch.tensor(0, device=env.device)

    # Accumulate power
    names = [
        "boom_left_prismatic_joint",
        "boom_right_prismatic_joint",
        "arm_prismatic_joint",
        "bucket_curl_prismatic_joint",
    ]

    speeds = robot.joint_interface.velocities(names)
    efforts = robot.joint_interface.joint_efforts(names)

    total_power = 0.0
    for name, vel in speeds.items():
        total_power += vel * efforts[name]

    dt = simulation().getTimeStep()

    return torch.tensor(total_power * (1.0 / dt), device=env.device)


def max_depth_tracking_reward(
    env,
    robot_cfg: SceneEntityCfg,
    fill_threshold: float = 0.5,
    pullup_zone_width=1.0,
    scaling=-0.01,
    max_depth_threshold=-0.5,
) -> torch.Tensor:
    """
    R4 per-timestep reward for being close to max-depth
    """
    robot = env.scene.assets[robot_cfg.name]

    # Get shovel fraction
    shovel = env.scene.terrain.terrain.getShovels()[0]
    shovel_fraction = shovel.getDeadLoadFraction()

    condition_1 = shovel_fraction > fill_threshold

    base_position = robot.imu.get_position()
    distance_to_base = (robot.get_bucket_position() - base_position).length()
    PD = 3  # lite mer än minsta avståndet
    condition_2 = distance_to_base < PD + pullup_zone_width

    # Early return 0 if full or close enough to base
    if condition_1 or condition_2:
        return torch.tensor(0, device=env.device)

    # Get max-depth
    if isinstance(max_depth_threshold, str):
        # Get parameter named <threshold> from env
        max_depth_threshold = getattr(env, max_depth_threshold, None)

    # Get shovel depth
    position = robot.get_bucket_position()
    depth = position.z()

    value = np.exp(scaling * np.square(depth - max_depth_threshold))

    dt = simulation().getTimeStep()

    return torch.tensor(value * (1 / dt), device=env.device)


def negative_termination_reward(
    env,
) -> torch.Tensor:
    """
    Collect all negative rewards?
    """
    # Only give reward at termination
    if not env.termination_manager.terminated:
        return torch.tensor(0, device=env.device)

    # Find termination reason
    termination_reason = ""
    for k, v in env.termination_manager._term_dones.items():
        if v:
            termination_reason = k

    if termination_reason in ["full_bucket", "partially_filled_bucket", "max_steps"]:
        reward = 0
    else:
        reward = 1

    dt = simulation().getTimeStep()

    return torch.tensor(reward / dt, device=env.device)


# ─────────────────── ISAAC-LAB STYLE MODULAR REWARDS ─────────────────── #


def bucket_stone_distance(
    env,
    robot_cfg: SceneEntityCfg,
    stone_cfg: SceneEntityCfg,
    std: float = 0.5,
) -> torch.Tensor:
    """Distance-based reward guiding the bucket toward the stone.

    Returns ``1 - tanh(dist / std)`` so the reward is 1.0 when the bucket tip
    touches the stone and decays smoothly with distance.
    """
    robot = cast(KomatsuExcavator, env.scene.assets[robot_cfg.name])
    stone = cast(MeshObject, env.scene.assets[stone_cfg.name])

    tip_pos_agx = robot.get_tip_position()
    tip_pos = torch.tensor([tip_pos_agx.x(), tip_pos_agx.y(), tip_pos_agx.z()], device=env.device)
    stone_pos = vec3_to_tensor(stone.get_position(), env.device)

    dist = torch.norm(tip_pos - stone_pos)
    reward = 1.0 - torch.tanh(dist / std)

    env.extras["bucket_stone_dist"] = float(dist)
    return reward


def stone_capture_score(
    env,
    robot_cfg: SceneEntityCfg,
    stone_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Smooth capture gate: product of *past-tip* and *above-floor* sigmoids.

    Reuses the local-frame logic from the original ``rock_reach_reward``.
    Returns a value in [0, 1] that is high when the stone sits inside the
    bucket's scoop volume.
    """
    robot = cast(KomatsuExcavator, env.scene.assets[robot_cfg.name])
    stone = cast(MeshObject, env.scene.assets[stone_cfg.name])

    tip_pos_agx = robot.get_tip_position()
    tip_rot_agx = robot.get_tip_rotation().asVec4()

    tip_pos = torch.tensor([tip_pos_agx.x(), tip_pos_agx.y(), tip_pos_agx.z()], device=env.device)
    tip_rot_xyzw = torch.tensor(
        [tip_rot_agx.x(), tip_rot_agx.y(), tip_rot_agx.z(), tip_rot_agx.w()],
        device=env.device,
    )
    rock_pos = vec3_to_tensor(stone.get_position(), env.device)

    # Rock position in bucket-local frame
    vec_to_rock_world = rock_pos - tip_pos
    vec_to_rock_local = rotate_vector_by_quat_xyzw(tip_rot_xyzw, vec_to_rock_world, inverse=True)

    # Smooth score for being past the tip (front-to-back)
    smooth_past_tip = 0.5 * (torch.tanh(80 * (vec_to_rock_local[0] - 0.15)) + 1.0)

    # Smooth score for correct height inside the bucket
    height_in_bucket_error = torch.abs(vec_to_rock_local[2] - 0.3)
    smooth_above_floor = torch.exp(-30.0 * height_in_bucket_error**2)

    score = smooth_past_tip * smooth_above_floor

    env.extras["smooth_capture_score"] = float(score)
    return score


def stone_is_lifted(
    env,
    stone_cfg: SceneEntityCfg,
    min_height: float = 1.5,
) -> torch.Tensor:
    """Binary reward: 1.0 when the stone's z-coordinate exceeds *min_height*."""
    stone = cast(MeshObject, env.scene.assets[stone_cfg.name])
    stone_z = stone.get_position().z()
    return torch.tensor(1.0 if stone_z > min_height else 0.0, device=env.device)


def stone_goal_tracking(
    env,
    stone_cfg: SceneEntityCfg,
    robot_cfg: SceneEntityCfg,
    std: float = 0.3,
    min_height: float = 1.0,
) -> torch.Tensor:
    """Gated goal-tracking: ``(stone_z > min_height) * (1 - tanh(d / std))``.

    The target position is read from ``env.scene.cfg.target_position``.
    """
    stone = cast(MeshObject, env.scene.assets[stone_cfg.name])
    stone_pos = vec3_to_tensor(stone.get_position(), env.device)

    target = torch.tensor(env.scene.cfg.target_position, device=env.device, dtype=torch.float32)
    dist = torch.norm(stone_pos - target)
    tracking = 1.0 - torch.tanh(dist / std)

    gate = 1.0 if stone_pos[2].item() > min_height else 0.0
    reward = gate * tracking

    env.extras["stone_goal_dist"] = float(dist)
    env.extras["stone_goal_tracking"] = float(reward)
    return reward


# ─────────────────── ISAAC-LAB STYLE REGULARIZATION ─────────────────── #


def action_rate_l2(env) -> torch.Tensor:
    """L2-squared penalty on the rate of change of actions (scalar-safe)."""
    return torch.sum(torch.square(env.action_manager.action - env.action_manager.prev_action))


def joint_torques_l2(
    env,
    robot_cfg: SceneEntityCfg,
    joint_names: Sequence[str] | None = None,
) -> torch.Tensor:
    """Normalized mean of squared joint efforts (torques / forces).

    AGX hydraulic torques can be ~1e5 N·m, so raw squared sums explode.
    We normalize by 1e10 and average over joints, then clamp to [0, 2].
    """
    robot = cast(KomatsuExcavator, env.scene.assets[robot_cfg.name])
    assert isinstance(robot, Articulation)

    joint_names = joint_names if joint_names is not None else list(robot.joint_interface.actuated_joints.keys())
    efforts = robot.joint_interface.joint_efforts(joint_names)
    total = sum(effort**2 for effort in efforts.values())
    normalized = (total / 1e10) / max(len(joint_names), 1)
    return torch.tensor(normalized, device=env.device, dtype=torch.float32).clamp(0.0, 2.0)


def joint_vel_l2(
    env,
    robot_cfg: SceneEntityCfg,
    joint_names: Sequence[str] | None = None,
) -> torch.Tensor:
    """Normalized mean of squared joint velocities.

    Averaged over joints and clamped to prevent reward explosion.
    """
    robot = cast(KomatsuExcavator, env.scene.assets[robot_cfg.name])
    assert isinstance(robot, Articulation)

    joint_names = joint_names if joint_names is not None else list(robot.joint_interface.actuated_joints.keys())
    vels = robot.joint_interface.velocities(joint_names)
    total = sum(v**2 for v in vels.values())
    normalized = total / max(len(joint_names), 1)
    return torch.tensor(normalized, device=env.device, dtype=torch.float32).clamp(0.0, 2.0)


def bucket_curl_reward(
    env,
    robot_cfg: SceneEntityCfg,
    desired_curl: float,
    std: float = 0.1,
) -> torch.Tensor:
    """
    Reward for matching the bucket curl joint to a desired angle.

    Uses a Gaussian kernel exp(-(error^2) / (2 * std^2)) so the reward
    is 1.0 when the curl matches exactly and falls off with std.

    Args:
        desired_curl: Target curl angle (radians). Set in RewardTermCfg params —
                      not a command, so it is fixed for the life of the config.
        std:          Width of the Gaussian (default 0.1 rad ≈ 5.7°).
    """
    robot = cast(KomatsuExcavator, env.scene.assets[robot_cfg.name])
    current_curl = robot.get_bucket_curl()
    error = current_curl - desired_curl
    reward = torch.exp(torch.tensor(-(error**2) / (2 * std**2), device=env.device))
    return reward


def digging_direction_reward(
    env,
    robot_cfg: SceneEntityCfg,
    frame_name: str | None = None,
) -> torch.Tensor:
    """
    Reward digging in teeth direction.
    Punish pushing down transverse
    OK to lift up transverse

    """
    robot = cast(KomatsuExcavator, env.scene.assets[robot_cfg.name])

    # Get shovel fraction
    shovel = env.scene.terrain.terrain.getShovels()[0]
    if not shovel.isDigging():
        # No digging, return 0
        return torch.tensor(0, device=env.device)

    # Get bucket velocity
    bucket_velocity_w = robot.get_bucket_velocity()

    # Get bucket observer frame
    obs_frame = env.sim.getObserverFrame(frame_name)
    # Get velocity in bucket-frame
    v_local = obs_frame.transformVectorToLocal(bucket_velocity_w)

    v_x = v_local.x()
    # v_y = v_local.y()
    v_z = v_local.z()
    # comps = (abs(v_x), abs(v_y), abs(v_z))
    # max_axis = ("x", "y", "z")[int(np.argmax(comps))]
    # print(f"bucket_v_local=(x={v_x:.3f}, y={v_y:.3f}, z={v_z:.3f}) max_axis={max_axis}")

    # dig direction is -x, z is up
    dig_reward = -v_x
    down_penalty = -max(0.0, -v_z)

    value = dig_reward + down_penalty
    # print(f"value:{value}")

    dt = simulation().getTimeStep()

    return torch.tensor(value * (1 / dt), device=env.device)

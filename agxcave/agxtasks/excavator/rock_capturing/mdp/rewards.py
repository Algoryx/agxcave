import torch
import math
import agx
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg


def rock_position_tracking_reward(
    env,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg(name="stone"),
    k_pos: float = 60.0,
    reward_scale: float = 1.0
) -> torch.Tensor:
    """
    Enhanced position tracking with adaptive scaling based on task phase.
    Higher reward when rock is closer to bucket.
    """
    robot = env.scene.assets[robot_cfg.name]
    stone = env.scene.assets[object_cfg.name]

    # Rock and target positions
    p_rock_w = stone.get_position()
    target_pos = getattr(env, "target_position", [0.0, 5.0, 2.0])
    p_target_w = agx.Vec3(*target_pos)

    # Transform to robot frame
    p_rock_robot = robot.imu.transform_point_to_local(p_rock_w)
    p_target_robot = robot.imu.transform_point_to_local(p_target_w)

    # Get bucket position for proximity bonus
    bucket_pos_robot = robot.tool.tool_tip.getPosition()
    bucket_pos_robot = robot.imu.transform_point_to_local(bucket_pos_robot)

    # Distance to target
    error_vec = torch.tensor([
        p_rock_robot[0] - p_target_robot[0],
        p_rock_robot[1] - p_target_robot[1],
        p_rock_robot[2] - p_target_robot[2]
    ], device=env.device)

    error_norm_sq = torch.sum(error_vec**2)

    # Distance to bucket (for proximity bonus)
    bucket_dist = torch.tensor([
        p_rock_robot[0] - bucket_pos_robot[0],
        p_rock_robot[1] - bucket_pos_robot[1],
        p_rock_robot[2] - bucket_pos_robot[2]
    ], device=env.device)

    bucket_dist_norm = torch.norm(bucket_dist)

    # Adaptive scaling: higher reward when rock is near bucket
    proximity_scale = torch.exp(-2.0 * bucket_dist_norm)
    adaptive_scale = reward_scale * (1.0 + 0.5 * proximity_scale)

    # Exponential position tracking reward
    reward = adaptive_scale * torch.exp(-k_pos * error_norm_sq)

    return reward


def velocity_tracking_reward(
    env,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
    k_vel: float = 10.0,
    reward_scale: float = 0.3
) -> torch.Tensor:
    """
    Rewards smooth velocity tracking for stable rock manipulation.
    """
    robot = env.scene.assets[robot_cfg.name]

    # Get current end-effector velocity
    ee_vel_w = robot.tool.tool_tip.getVelocity()
    ee_vel_robot = robot.imu.transform_vector_to_local(ee_vel_w)

    # Target velocity (can be set based on task phase)
    target_vel = getattr(env, "target_ee_velocity", [0.0, 0.0, 0.0])

    vel_error = torch.tensor([
        ee_vel_robot[0] - target_vel[0],
        ee_vel_robot[1] - target_vel[1],
        ee_vel_robot[2] - target_vel[2]
    ], device=env.device)

    vel_error_norm = torch.norm(vel_error)

    # Exponential velocity tracking reward
    reward = reward_scale * torch.exp(-k_vel * vel_error_norm**2)

    return reward


# ─────────────────── Control Quality Rewards ─────────────────── #

def action_smoothness_penalty(
    env,
    penalty_scale: float = 0.5,
    use_l2: bool = False
) -> torch.Tensor:
    """
    Enhanced smoothness penalty with optional L2 norm.
    """
    if (not hasattr(env.action_manager, 'prev_action') or
            env.action_manager.prev_action is None):
        return torch.tensor(0.0, device=env.device)

    action_diff = env.action_manager.action - env.action_manager.prev_action

    if use_l2:
        # L2 norm for stronger penalty on large changes
        smoothness_penalty = -penalty_scale * torch.norm(action_diff)**2
    else:
        # L1 norm (original)
        smoothness_penalty = -penalty_scale * torch.sum(torch.abs(action_diff))

    return smoothness_penalty


def control_effort_penalty(
    env,
    penalty_scale: float = 0.001
) -> torch.Tensor:
    """
    Penalizes excessive control effort to encourage efficiency.
    """
    if (not hasattr(env.action_manager, 'action') or
            env.action_manager.action is None):
        return torch.tensor(0.0, device=env.device)

    actions = env.action_manager.action
    if torch.is_tensor(actions):
        actions = actions.squeeze()
    else:
        actions = torch.tensor(actions, dtype=torch.float32, device=env.device)

    # Quadratic penalty on action magnitudes
    effort_penalty = -penalty_scale * torch.norm(actions)**2

    return effort_penalty


# ─────────────────── Safety and Constraint Rewards ─────────────────── #

def chassis_stability_reward(
    env,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
    k_tilt: float = 5.0,
    reward_scale: float = 0.2
) -> torch.Tensor:
    """
    Enhanced chassis stability with exponential penalty.
    """
    robot = env.scene.assets[robot_cfg.name]
    roll, pitch, yaw = robot.imu.get_rpy()

    # Exponential penalty for tilt
    tilt_magnitude = roll**2 + pitch**2
    reward = reward_scale * torch.exp(-k_tilt * torch.tensor(tilt_magnitude))

    return torch.tensor(reward, device=env.device)


def joint_limit_penalty(
    env,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
    soft_limit_ratio: float = 0.9,
    penalty_scale: float = 1.0
) -> torch.Tensor:
    """
    Soft penalty as joints approach limits.
    """
    penalty = 0.0

    # Check each joint's position relative to limits
    joint_positions = env.scene.assets[robot_cfg.name].signals.get_outputs(
        "pos_l_boom_cyl", "pos_arm_cyl", "pos_bucket_cyl",
        "pos_bucket_hinge", "pos_bucket_l_tilt_cyl"
    )

    # Define joint limits (these should match your robot's actual limits)
    joint_limits = {
        0: (0.0, 0.5),    # boom
        1: (0.0, 0.8),    # arm
        2: (0.0, 0.6),    # bucket
        3: (-1.57, 1.57),  # bucket hinge
        4: (-0.3, 0.3),   # tilt
    }

    for i, pos in enumerate(joint_positions):
        if i in joint_limits:
            low, high = joint_limits[i]
            range_size = high - low
            soft_low = low + (1 - soft_limit_ratio) * range_size
            soft_high = high - (1 - soft_limit_ratio) * range_size

            if pos < soft_low:
                penalty -= (penalty_scale *
                            ((soft_low - pos) / (soft_low - low))**2)
            elif pos > soft_high:
                penalty -= (penalty_scale *
                            ((pos - soft_high) / (high - soft_high))**2)

    return torch.tensor(penalty, device=env.device)


# ─────────────────── Task Progress Rewards ─────────────────── #

def rock_grasp_bonus(
    env,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg(name="stone"),
    grasp_threshold: float = 0.3,
    bonus_scale: float = 2.0
) -> torch.Tensor:
    """
    Bonus reward when rock is within grasping distance of bucket.
    """
    robot = env.scene.assets[robot_cfg.name]
    stone = env.scene.assets[object_cfg.name]

    # Get positions
    p_rock_w = stone.get_position()
    bucket_pos_w = robot.tool.tool_tip.getPosition()

    # Calculate distance
    distance = torch.tensor(
        math.sqrt(
            (p_rock_w[0] - bucket_pos_w[0])**2 +
            (p_rock_w[1] - bucket_pos_w[1])**2 +
            (p_rock_w[2] - bucket_pos_w[2])**2
        ),
        device=env.device
    )

    # Bonus if within threshold
    if distance < grasp_threshold:
        bonus = bonus_scale * (1.0 - distance / grasp_threshold)
        return bonus

    return torch.tensor(0.0, device=env.device)


def rock_height_progress(
    env,
    object_cfg: SceneEntityCfg = SceneEntityCfg(name="stone"),
    reward_scale: float = 0.5
) -> torch.Tensor:
    """
    Rewards lifting the rock towards target height.
    """
    stone = env.scene.assets[object_cfg.name]

    # Current and target heights
    current_height = stone.get_position()[2]
    target_pos = getattr(env, "target_position", [0.0, 5.0, 2.0])
    target_height = target_pos[2]

    # Initial height (stored at episode start)
    if not hasattr(env, "initial_rock_height"):
        env.initial_rock_height = current_height

    # Progress ratio (0 to 1)
    height_diff = target_height - env.initial_rock_height
    if abs(height_diff) > 0.01:
        progress = (current_height - env.initial_rock_height) / height_diff
        progress = torch.clamp(
            torch.tensor(progress, device=env.device), 0.0, 1.0)
        reward = reward_scale * progress
    else:
        reward = torch.tensor(0.0, device=env.device)

    return reward


def constant_baseline_reward(env, baseline: float = 0.025) -> torch.Tensor:
    """
    Constant positive baseline to encourage exploration.
    """
    return torch.tensor(baseline, device=env.device)
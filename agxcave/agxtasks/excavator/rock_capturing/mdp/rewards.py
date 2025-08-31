import torch
import math
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg

# ─────────────────── PHASE 1: APPROACH ─────────────────── #


def bucket_approach_stone_reward(
    env,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg(name="stone"),
    max_distance: float = 5.0,
    k_approach: float = 1.0,
) -> torch.Tensor:
    """Reward bucket for approaching the stone with better scaling"""
    robot = env.scene.assets[robot_cfg.name]
    stone = env.scene.assets[object_cfg.name]
    
    bucket_pos_w = robot.tool.tool_tip.getPosition()
    stone_pos_w = stone.get_position()
    
    # Calculate distance using torch operations consistently
    bucket_pos_t = torch.tensor(
        [bucket_pos_w[0], bucket_pos_w[1], bucket_pos_w[2]], 
        device=env.device, dtype=torch.float32)
    stone_pos_t = torch.tensor(
        [stone_pos_w[0], stone_pos_w[1], stone_pos_w[2]], 
        device=env.device, dtype=torch.float32)
    
    distance = torch.norm(stone_pos_t - bucket_pos_t)
    
    # Much gentler exponential reward - normalize by max expected distance
    normalized_distance = torch.clamp(distance / max_distance, 0.0, 1.0)
    reward = torch.exp(-k_approach * normalized_distance)
    
    return reward

# ─────────────────── PHASE 2: GRASP ─────────────────── #


def rock_grasp_bonus(
    env,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg(name="stone"),
    grasp_threshold: float = 0.3,
) -> torch.Tensor:
    """Bonus when rock is within grasping distance - continuous reward"""
    robot = env.scene.assets[robot_cfg.name]
    stone = env.scene.assets[object_cfg.name]

    bucket_pos_w = robot.tool.tool_tip.getPosition()
    stone_pos_w = stone.get_position()

    # Use torch operations consistently
    bucket_pos_t = torch.tensor(
        [bucket_pos_w[0], bucket_pos_w[1], bucket_pos_w[2]], 
        device=env.device, dtype=torch.float32)
    stone_pos_t = torch.tensor(
        [stone_pos_w[0], stone_pos_w[1], stone_pos_w[2]], 
        device=env.device, dtype=torch.float32)
    
    distance = torch.norm(stone_pos_t - bucket_pos_t)

    # Continuous reward instead of binary - smoother learning
    reward = torch.clamp(1.0 - distance / grasp_threshold, 0.0, 1.0)
    return reward

# ─────────────────── PHASE 3: TRANSPORT ─────────────────── #


def rock_position_to_target_reward(
    env,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg(name="stone"),
    k_pos: float = 1.0,
) -> torch.Tensor:
    """Progressive reward for stone getting closer to target"""
    robot = env.scene.assets[robot_cfg.name]
    stone = env.scene.assets[object_cfg.name]

    bucket_pos_w = robot.tool.tool_tip.getPosition()
    stone_pos_w = stone.get_position()
    target_pos = getattr(env, "target_position", [0.0, 5.0, 2.0])
    
    # Use torch operations consistently
    bucket_pos_t = torch.tensor(
        [bucket_pos_w[0], bucket_pos_w[1], bucket_pos_w[2]], 
        device=env.device, dtype=torch.float32)
    stone_pos_t = torch.tensor(
        [stone_pos_w[0], stone_pos_w[1], stone_pos_w[2]], 
        device=env.device, dtype=torch.float32)
    target_pos_t = torch.tensor(
        target_pos, device=env.device, dtype=torch.float32)
    
    bucket_stone_dist = torch.norm(stone_pos_t - bucket_pos_t)
    stone_target_dist = torch.norm(stone_pos_t - target_pos_t)
    
    # Progressive reward based on stone-target distance
    max_target_distance = 10.0  # Adjust based on your environment
    base_reward = torch.clamp(
        1.0 - stone_target_dist / max_target_distance, 0.0, 1.0)
    
    # Higher reward when stone is being carried (close to bucket)
    carry_threshold = 0.4
    if bucket_stone_dist < carry_threshold:
        # Being carried - give full reward
        reward = torch.exp(-k_pos * (stone_target_dist / max_target_distance))
    else:
        # Not being carried - give reduced reward
        reward = 0.3 * base_reward
    
    return reward


def task_completion_bonus(
    env,
    object_cfg: SceneEntityCfg = SceneEntityCfg(name="stone"),
    target_threshold: float = 0.5,
) -> torch.Tensor:
    """Completion bonus with smooth scaling near target"""
    stone = env.scene.assets[object_cfg.name]
    stone_pos = stone.get_position()
    target_pos = getattr(env, "target_position", [0.0, 5.0, 2.0])
    
    # Use torch operations consistently
    stone_pos_t = torch.tensor(
        [stone_pos[0], stone_pos[1], stone_pos[2]], 
        device=env.device, dtype=torch.float32)
    target_pos_t = torch.tensor(
        target_pos, device=env.device, dtype=torch.float32)
    
    distance = torch.norm(stone_pos_t - target_pos_t)
    
    # Smooth completion bonus - stronger as you get closer
    if distance < target_threshold:
        # Scale from 1.0 at threshold to 10.0 at target
        proximity_factor = 1.0 - (distance / target_threshold)
        bonus = 1.0 + 9.0 * proximity_factor  # 1.0 to 10.0
        return torch.tensor(bonus, device=env.device, dtype=torch.float32)
    
    return torch.tensor(0.0, device=env.device, dtype=torch.float32)

# ─────────────────── Control Quality Rewards ─────────────────── #


def action_smoothness_penalty(
    env,
    use_l2: bool = False
) -> torch.Tensor:
    """
    Enhanced smoothness penalty with optional L2 norm.
    """
    action_diff = env.action_manager.action - env.action_manager.prev_action

    if use_l2:
        # L2 norm for stronger penalty on large changes
        smoothness_penalty = -torch.norm(action_diff)**2
    else:
        # L1 norm (original)
        smoothness_penalty = -torch.sum(torch.abs(action_diff))

    return smoothness_penalty


def control_effort_penalty(
    env,
) -> torch.Tensor:
    """
    Penalizes excessive control effort to encourage efficiency.
    """
    actions = env.action_manager.action

    # Quadratic penalty on action magnitudes
    effort_penalty = torch.norm(actions)**2

    return effort_penalty


# ─────────────────── Safety and Constraint Rewards ─────────────────── #

def chassis_stability_reward(
    env,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
    k_tilt: float = 5.0,
) -> torch.Tensor:
    """
    Enhanced chassis stability with exponential penalty.
    """
    robot = env.scene.assets[robot_cfg.name]
    roll, pitch, yaw = robot.imu.get_rpy()

    # Exponential penalty for tilt
    tilt_magnitude = roll**2 + pitch**2
    reward = torch.exp(-k_tilt * torch.tensor(tilt_magnitude))

    return torch.tensor(reward, device=env.device)



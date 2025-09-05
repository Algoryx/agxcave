import torch
import math
import agx
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.utils.agx_utils import vec3_to_tensor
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
    
    bucket_pos_w = robot.get_bucket_center()
    stone_pos_w = stone.get_position()
    
    # Calculate distance using torch operations consistently
    bucket_pos_t = vec3_to_tensor(bucket_pos_w, env.device)
    stone_pos_t = vec3_to_tensor(stone_pos_w, env.device)
    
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

    bucket_pos_w = robot.get_bucket_center()
    stone_pos_w = stone.get_position()

    # Use torch operations consistently
    bucket_pos_t = vec3_to_tensor(bucket_pos_w, env.device)
    stone_pos_t = vec3_to_tensor(stone_pos_w, env.device)
    
    distance = torch.norm(stone_pos_t - bucket_pos_t)

    # Continuous reward instead of binary - smoother learning
    reward = torch.clamp(1.0 - distance / grasp_threshold, 0.0, 1.0)
    return reward


def stone_inside_bucket_reward(
    env,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg(name="stone"),
) -> torch.Tensor:
    """Reward when stone is actually inside the bucket opening (not just close)"""
    robot = env.scene.assets[robot_cfg.name]
    stone = env.scene.assets[object_cfg.name]
    
    bucket_tip_pos = robot.tool.tool_tip.getPosition()
    bucket_tip_t = vec3_to_tensor(bucket_tip_pos, env.device)
    stone_pos_t = vec3_to_tensor(stone.get_position(), env.device)
    
    # Get bucket opening direction (should point toward stone when scooping)
    bucket_opening_t = vec3_to_tensor(robot.get_bucket_opening_direction(), env.device)
    bucket_opening_t = bucket_opening_t / (torch.norm(bucket_opening_t) + 1e-6)
    
    # Vector from tip to stone
    tip_to_stone = stone_pos_t - bucket_tip_t
    distance = torch.norm(tip_to_stone)
    
    # Check if stone is "in front of" the bucket opening (inside the scoop zone)
    tip_to_stone_normalized = tip_to_stone / (distance + 1e-6)
    alignment = torch.dot(bucket_opening_t, tip_to_stone_normalized)
    
    # Reward only when stone is close AND in front of bucket opening
    proximity_reward = torch.exp(-5.0 * distance)  # Close to tip
    inside_bucket = torch.clamp(alignment, 0.0, 1.0)  # In front of opening
    
    return proximity_reward * inside_bucket


def proper_scooping_angle_reward(
    env,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),  
    object_cfg: SceneEntityCfg = SceneEntityCfg(name="stone"),
) -> torch.Tensor:
    """Reward proper scooping approach - bucket opening angled toward stone"""
    robot = env.scene.assets[robot_cfg.name]
    stone = env.scene.assets[object_cfg.name]
    
    bucket_tip_pos = robot.tool.tool_tip.getPosition()
    bucket_tip_t = vec3_to_tensor(bucket_tip_pos, env.device)
    stone_pos_t = vec3_to_tensor(stone.get_position(), env.device)
    bucket_opening_t = vec3_to_tensor(robot.get_bucket_opening_direction(), env.device)
    bucket_opening_t = bucket_opening_t / (torch.norm(bucket_opening_t) + 1e-6)
    
    # Direction from tip to stone  
    to_stone = stone_pos_t - bucket_tip_t
    distance = torch.norm(to_stone)
    to_stone_normalized = to_stone / (distance + 1e-6)
    
    # Reward when bucket opening faces stone (alignment > 0)
    alignment = torch.dot(bucket_opening_t, to_stone_normalized)
    
    # Only active when close (distance gate)
    distance_gate = torch.sigmoid(-(distance - 0.3) * 10.0)
    
    # Reward positive alignment (opening faces stone)
    scooping_reward = torch.clamp(alignment, 0.0, 1.0)
    
    return distance_gate * scooping_reward

def bucket_orientation_for_scooping_reward(env,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg(name="stone"),
) -> torch.Tensor:
    robot = env.scene.assets[robot_cfg.name]
    stone = env.scene.assets[object_cfg.name]

    stone_pos_t  = vec3_to_tensor(stone.get_position(), env.device)
    bucket_pos_t = vec3_to_tensor(robot.get_bucket_center(), env.device)
    bucket_fwd_t = vec3_to_tensor(robot.get_bucket_opening_direction(), env.device)

    to_stone = stone_pos_t - bucket_pos_t
    dist = torch.norm(to_stone)
    to_stone = to_stone / (dist + 1e-6)
    bucket_fwd_t = bucket_fwd_t / (torch.norm(bucket_fwd_t) + 1e-6)  # FIX

    # cosine in [-1,1] → [0,1]
    alignment = torch.dot(bucket_fwd_t, to_stone)
    orientation = (alignment + 1.0) * 0.5

    # make orientation matter only when near (smooth gate)
    near_gate = torch.exp(-10.0 * dist)           # weight grows within ~10–20 cm
    return near_gate * orientation

# ─────────────────── PHASE 3: TRANSPORT ─────────────────── #

def rock_position_to_target_reward(env,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg(name="stone"),
    k_pos: float = 1.0,
    d_scale: float = 2.0,      # ~initial distance scale
) -> torch.Tensor:
    robot = env.scene.assets[robot_cfg.name]
    stone = env.scene.assets[object_cfg.name]
    b = vec3_to_tensor(robot.get_bucket_center(), env.device)
    s = vec3_to_tensor(stone.get_position(), env.device)
    t = vec3_to_tensor(getattr(env, "target_position", [0.0, 5.0, 2.0]), env.device)

    d_bucket = torch.norm(s - b)
    d_target = torch.norm(s - t)

    # very-near gate so transport reward only matters within ~20 cm
    near_gate = torch.sigmoid(-(d_bucket - 0.20) * 20.0)  # 0..1

    base = torch.exp(-k_pos * (d_target / d_scale))
    return near_gate * base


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
    stone_pos_t = vec3_to_tensor(stone_pos, env.device)
    target_pos_t = vec3_to_tensor(target_pos, env.device)
    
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



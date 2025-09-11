# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com

import torch
import math
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.utils.agx_utils import vec3_to_tensor

def stone_position_reached(env, object_cfg, threshold: float = 0.5):
    """Task completion when stone reaches target position."""
    # Get stone (object) position
    stone = env.scene.assets[object_cfg.name]
    stone_pos_t = vec3_to_tensor(stone.get_position(), env.device)
    
    target = env.scene.get_target_frame()
    target_pos_t = vec3_to_tensor(target.getPosition(), env.device)

    # Calculate distance to target
    distance = torch.norm(stone_pos_t[1:] - target_pos_t[1:])
    # Task is done if stone is within threshold distance of target
    done = distance < threshold
    return torch.tensor([done], device=env.device)

def too_deep_termination(env,
                      robot_cfg: SceneEntityCfg,
                      depth_threshold: float = -1.0) -> torch.Tensor:
    """Terminate episode if bucket goes too deep underground."""
    robot = env.scene.assets[robot_cfg.name]
    bucket_pos = robot.get_bucket_position()
    return torch.tensor([bucket_pos.z() < depth_threshold], device= env.device)

def stone_x_distance_termination(env,
                                stone_cfg: SceneEntityCfg,
                                x_distance_threshold: float = 2.0) -> torch.Tensor:
    """Terminate episode if stone moves too far away on the x-axis."""
    stone = env.scene.assets[stone_cfg.name]
    stone_pos = stone.get_position()
    # Check if stone has moved too far from initial x position (0.1)
    x_distance = abs(stone_pos.x() - 0.1)
    return torch.tensor([x_distance > x_distance_threshold], device=env.device)

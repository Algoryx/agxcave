# Viktor Wiberg | viktor.wiberg@algoryx.com
# Karam Daaboul | daaboul@fzi.de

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

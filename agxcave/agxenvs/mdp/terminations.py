import torch


def time_out(env, limit: int):
    # env.step_count you track in your ManagerBasedEnv
    timed_out = env.step_count >= limit
    return torch.tensor([timed_out], device= env.device)


def stone_position_reached(env, object_cfg, threshold: float = 0.5):
    """Task completion when stone reaches target position."""
    # Get stone (object) position
    stone = env.scene.assets[object_cfg.name]
    stone_pos = stone.get_position()
    
    # Convert to torch tensor
    stone_pos_tensor = torch.tensor([stone_pos[0], stone_pos[1], stone_pos[2]], device=env.device)
    
    # Get target position - check if environment has target_position attribute
    target_pos = getattr(env, "target_position", [0.0, 5.0, 2.0])
    target_pos_tensor = torch.tensor(target_pos, device=env.device)
    
    # Calculate distance to target
    distance = torch.norm(stone_pos_tensor - target_pos_tensor)
    
    # Task is done if stone is within threshold distance of target
    done = distance < threshold
    
    return torch.tensor([done], device=env.device)

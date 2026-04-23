import torch
from agxcave.agxenvs.manager_based_env import ManagerBasedEnv
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.assets.unitree.unitree import UnitreeH1

def base_height(
    env: ManagerBasedEnv, 
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"), 
    limit: float = 0.9
) -> torch.Tensor:
    """Terminate when the robot's base falls too far from the origin."""

    robot: UnitreeH1 = env.scene.assets[robot_cfg.name]
    
    # Get absolute Z of the pelvis
    pelvis_z = robot.ref_body.getPosition().z()
  
    has_fallen = abs(pelvis_z) > limit
    
    if has_fallen:
        env.extras["termination_reason"] = "fallen"
    
    return torch.tensor([has_fallen], device=env.device, dtype=torch.bool)


def time_out(env: ManagerBasedEnv, limit: int) -> torch.Tensor:
    """Terminate if the episode reaches the maximum step limit."""
    # env.step_count is tracked natively by agxcave's ManagerBasedEnv
    
    timed_out = env.step_count >= limit
    
    if timed_out:
        env.extras["termination_reason"] = "time_out"
        
    return torch.tensor([timed_out], device=env.device, dtype=torch.bool)
from typing import Dict
import torch
from agxcave.agxenvs.manager_based_env import ManagerBasedEnv
from agxcave.agxenvs.managers.manager_base import ManagerTermBase
from agxcave.agxenvs.managers import CurriculumTermCfg

class walking_curriculum(ManagerTermBase):
    """Expands velocity ranges and speeds up step cycle as the robot learns."""
    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        
        # Omar's exact Curriculum Parameters
        self.curriculum_threshold = 0.9  
        self.curriculum_increment = 0.5  
        self.max_lin_vel = 2.0
        self.min_lin_vel = -1.0 
        self.min_cycle_time = 0.54872

    def __call__(self, env: ManagerBasedEnv, **kwargs) -> Dict[str, float]:
        # Grab the live command term
        cmd_term = env.command_manager.get_term("base_velocity")
        
        current_backward_limit = cmd_term.cfg.ranges.lin_vel_x[0]
        current_forward_limit = cmd_term.cfg.ranges.lin_vel_x[1]
        
        range_expanded = 0.0
        
        # 1. ONLY evaluate curriculum if the robot survived a full 5000-step episode
        if env.step_count >= 5000:
            
            # Fetch the confirmed episode sums from the reward manager
            ep_sums = getattr(env.reward_manager, "_episode_sums", {})
            
            # 2. Check tracking reward
            if "tracking_lin_vel" in ep_sums:
                weight = env.reward_manager.get_term_cfg("tracking_lin_vel").weight
                # Divide by 5000 to get the mean step reward
                mean_tracking_rew = ep_sums["tracking_lin_vel"] / 5000.0
                # since the reward is weighted by 1.2 we need to divide the threshold by the weight to get the correct comparison value
                reward_threshold = self.curriculum_threshold * weight
                
                # 3. If the robot performed well, level up!
                if mean_tracking_rew >= reward_threshold:
                    
                    # Expand forward limit (up to +2.0)
                    new_max = min(current_forward_limit + self.curriculum_increment, self.max_lin_vel)
                    
                    # Expand backward limit (down to -1.0). Note we SUBTRACT the increment!
                    new_min = max(current_backward_limit - self.curriculum_increment, self.min_lin_vel)
                    
                    # Track if a boundary actually moved
                    if new_max != current_forward_limit or new_min != current_backward_limit:
                        range_expanded = 1.0
                    
                    # Apply the newly expanded range in both directions
                    cmd_term.cfg.ranges.lin_vel_x = (new_min, new_max)
                    current_forward_limit = new_max
                    current_backward_limit = new_min
                    
                    # Update the global cycle time!
                    current_cycle = getattr(env, "cycle_time", 0.64)
                    new_cycle_time = current_cycle * 0.95  
                    env.cycle_time = max(self.min_cycle_time, new_cycle_time) 

        # Return metrics to agxcave for logging!
        return {
            "curriculum/max_commanded_lin_vel_forward": current_forward_limit,
            "curriculum/max_commanded_lin_vel_backward": current_backward_limit,
            "curriculum/gait_cycle_time": getattr(env, "cycle_time", 0.64),
            "curriculum/range_expanded": range_expanded
        }
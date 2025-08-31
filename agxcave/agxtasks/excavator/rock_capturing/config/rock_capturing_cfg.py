# PPO-optimized config for easier rock capturing learning

from agxcave.agxtasks.excavator.rock_capturing.rock_capturing_cfg import RockCapturingEnvCfg
from agxcave.agxenvs.utils.configclass import configclass
#from agxcave.agxenvs.scene.scene_decorator_cfg import SceneDecoratorCfg


@configclass
class RockCapturingCfg(RockCapturingEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()


@configclass
class RockCapturingEasyEnvCfg(RockCapturingEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        #self.scene.scene_decorator = SceneDecoratorCfg(
        #actions_to_screen=False, 
        #observations_to_screen=True
        #)
                
        # Make task easier by placing stone much closer to excavator
        self.events.reset_stone.params["position_range"] = {
            "x": (-0.2, -0.2),  # No randomization
            "y": (4, 4),  # Fixed position
            "z": (0.5, 0.5),  # Fixed height
        }
        self.events.reset_stone.params["orientation_range"] = {
            "roll": (0.0, 0.0),  # No randomization
            "pitch": (0.0, 0.0), 
            "yaw": (0.0, 0.0),   # No randomization
        }
        
        # Fixed robot starting position for consistency
        self.events.randomize_attachment.params["position_range"] = {
            "Scene.excavator.RightBoomPrismatic": (0.05, 0.33998),  
            "Scene.excavator.ArmPrismatic": (-0.65, 0.0),          
            "Scene.excavator.BucketPrismatic": (-0.6, -0.4),          
        }
        
        # Disable bucket rotation and tilt to simplify action space
        self.actions.bucket_rot = None
        self.actions.bucket_tilt = None
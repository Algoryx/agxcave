# PPO-optimized config for easier rock capturing learning

from agxcave.agxtasks.excavator.rock_capturing.rock_capturing_cfg import RockCapturingEnvCfg
from agxcave.agxtasks.excavator.rock_capturing.rock_capturing_vision_cfg import RockCapturingEnvCfg as RockCapturingVisionEnvCfg
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.scene.materials.contact_material_cfg import ContactMaterialCfg, ContactMaterialParametersCfg, AssetMaterialRef, TerrainMaterialRef


@configclass
class RockCapturingCfg(RockCapturingEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()


@configclass
class RockCapturingEasyEnvCfg(RockCapturingEnvCfg):
    def __post_init__(self):
        super().__post_init__()

                
        # Make task easier by placing stone much closer to excavator
        self.events.reset_stone.params["position_range"] = {
            "x": (0.0, 0.0),  # No randomization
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

        self.terminations.max_steps.params["limit"] = 1000
        
        # Disable bucket rotation and tilt to simplify action space
        self.actions.bucket_rot = None
        self.actions.bucket_tilt = None

        self.scene.stone.density = 2500.0
        self.scene.stone.scale = (0.00075, 0.00075, 0.00075)

        # Update stone-particle contact material for better grip (prevent sliding)
        self.scene.stone_particle_cm = ContactMaterialCfg(
            entity1     = AssetMaterialRef(asset_name="stone"),
            entity2     = TerrainMaterialRef(variant="particle"),
            mode        = "create",
            parameters  = ContactMaterialParametersCfg(
                youngs_modulus           = 3.0e10,
                restitution              = 0.05,
                friction_coefficient     = 1.2,           # very high friction to prevent sliding
                rolling_resistance_coefficient = 0.3,     # prevent rolling on loose particles
            ),
        )
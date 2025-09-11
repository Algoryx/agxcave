# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com

# PPO-optimized config for easier rock capturing learning

from agxcave.agxtasks.excavator.rock_capturing.config.rock_capturing_cfg import RockCapturingEnvCfg
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    ContactMaterialCfg,
    ContactMaterialParametersCfg,
    AssetMaterialRef,
    TerrainMaterialRef,
)


@configclass
class RockCapturingEasyEnvCfg(RockCapturingEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.terminations.max_steps.params["limit"] = 500
        # Disable bucket rotation and tilt to simplify action space
        self.actions.bucket_rot = None  
        #self.actions.bucket_tilt = None
        self.curriculums = None
        self.scene.stone.density = 2000.0
        self.scene.stone.scale = (0.0006, 0.0006, 0.0006)
        #self.events.reset_stone.params["position_range"]["y"] = (4, 4)

@configclass
class RockCapturingEasy2EnvCfg(RockCapturingEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.terminations.max_steps.params["limit"] = 500
        # Disable bucket rotation and tilt to simplify action space
        self.actions.bucket_tilt = None
        self.scene.stone.density = 2000.0
        self.scene.stone.scale = (0.0006, 0.0006, 0.0006)
# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

import math
from agxcave.agxenvs.managers import CostTermCfg
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.utils.configclass import configclass
from .push_cfg import (
    RobotPushingEnvCfg, ReachSceneCfg, CommandsCfg,
    ActionCfg, RewardsCfg, ObservationsCfg,
    TerminationsCfg, EventsCfg
)
import agxcave.agxtasks.manipulation.push.mdp as mdp

@configclass
class CostsCfg:
    """Cost terms for safe RL in the pushing task."""
    
    # Cost for joint velocity limits
    action_cost = CostTermCfg(
        func= mdp.action_cost,
        weight=1.0
    )

@configclass
class RobotPushingSafeEnvCfg(RobotPushingEnvCfg):
    """Safe version of the robot pushing environment configuration.
    
    This configuration extends the base pushing environment by adding cost management
    for safe RL. The costs include:
    - Joint velocity limits
    - Joint torque limits
    - Tool position limits
    """
    
    # Add costs configuration
    costs: CostsCfg = CostsCfg()
    
    def validate(self):
        """Validate the configuration."""
        super().validate()
        assert self.costs is not None, "costs cfg required for safe RL" 
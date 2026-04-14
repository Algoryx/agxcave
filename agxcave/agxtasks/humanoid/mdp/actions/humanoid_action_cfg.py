from typing import Dict
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.managers.action_manager import ActionTerm
from agxcave.agxenvs.mdp.actions.actions_cfg import JointActionCfg

# Import the logic file we are about to create
from . import humanoid_action

@configclass
class HumanoidJointPositionActionCfg(JointActionCfg):
    """Configuration for Humanoid Joint Position Actions."""
    class_type: type[ActionTerm] = humanoid_action.HumanoidJointPositionAction

    # We add ref_p so the action class can add the default rest angles
    ref_p: Dict[str, float] = None
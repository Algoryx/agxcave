from typing import Mapping

from agxcave.agxenvs.utils.configclass import MISSING, configclass
from agxcave.agxenvs.managers.action_manager import ActionTerm
from agxcave.agxenvs.mdp.actions.actions_cfg import JointActionCfg

from . import humanoid_action


@configclass
class HumanoidJointPositionActionCfg(JointActionCfg):
    """Configuration for Humanoid Joint Position Actions."""
    class_type: type[ActionTerm] = humanoid_action.HumanoidJointPositionAction

    # Reference joint positions added to processed policy offsets.
    ref_p: Mapping[str, float] = MISSING

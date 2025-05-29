from dataclasses import MISSING

from agxcave.agxenvs.utils.configclass import configclass
from typing import Tuple, Dict, Optional, Union
from agxcave.agxenvs.managers.manager_term_cfg import ActionTermCfg
from agxcave.agxenvs.managers.action_manager import ActionTerm
from .joint_actions import JointTorqueActionTerm, JointActionTerm, JointVelocityAction


@configclass
class JointActionCfg(ActionTermCfg):
    asset_name: str = MISSING  
    joint_names: Tuple[str] = MISSING        
    scale:  Union[float, Dict[str, float]] = 1.0
    offset: Union[float, Dict[str, float]] = 0.0
    clip:   Optional[Dict[str, Tuple[float, float]]] = None
# ------------------------------------------------------------------ #
# velocity
# ------------------------------------------------------------------ #
@configclass
class JointVelocityActionCfg(JointActionCfg):
    class_type: type[ActionTerm] = JointVelocityAction
    use_default_offset: bool = True            # keep the old convenience flag

# ------------------------------------------------------------------ #
# torque
# ------------------------------------------------------------------ #
@configclass
class JointTorqueActionCfg(JointActionCfg):
    class_type: type[ActionTerm] = JointTorqueActionTerm
    max_torque: Tuple[float, float] = (550.0, 450.0)   # Nm per joint

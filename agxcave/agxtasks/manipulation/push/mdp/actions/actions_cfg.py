# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from dataclasses import MISSING
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.managers.manager_term_cfg import ActionTermCfg
from agxcave.agxenvs.managers.action_manager import ActionTerm
from .joint_actions import JointVelocityAction, JointTorqueActionTerm

@configclass
class JointActionCfg(ActionTermCfg):
    asset_name: str = MISSING    
    joint_names: list[str] = MISSING       # <-- ADD TYPE!
    scale: float | dict = 1.0
    offset: float | dict = 0.0
    clip: dict[str, tuple[float, float]] | None = None

@configclass
class JointVelocityActionCfg(JointActionCfg):
    class_type: type =  JointVelocityAction
    use_default_offset: bool = True

@configclass
class JointTorqueActionCfg(JointActionCfg):
    class_type: type =  JointTorqueActionTerm
    max_torque: tuple[float, float] = (550.0, 450.0)   # Nm per joint

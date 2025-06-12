# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from dataclasses import MISSING
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.managers.manager_term_cfg import ActionTermCfg
from .joint_actions import JointVelocityActionTerm

@configclass
class JointActionCfg(ActionTermCfg):
    asset_name: str = MISSING
    signal_names: list[str] = MISSING
    scale: float | dict = 1.0
    offset: float | dict = 0.0
    clip: dict[str, tuple[float, float]] | None = None

@configclass
class JointVelocityActionCfg(JointActionCfg):
    class_type: type =  JointVelocityActionTerm
    use_default_offset: bool = True

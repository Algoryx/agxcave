from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.managers.action_manager import ActionTerm, ActionTermCfg

from . import joint_actions


@configclass
class JointActionCfg(ActionTermCfg):
    class_type: type[ActionTerm] = joint_actions.JointAction
    joint_names: tuple[str, ...] | None = None
    scale: float | dict[str, float] = 1.0
    offset: float | dict[str, float] = 0.0

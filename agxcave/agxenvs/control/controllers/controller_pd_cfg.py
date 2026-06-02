from agxcave.agxenvs.utils.configclass import configclass

from .controller_base_cfg import JointControllerBaseCfg
from . import controller_pd


@configclass
class IdealPDJointControllerCfg(JointControllerBaseCfg):
    """Configuration for an ideal PD controller."""

    class_type: type = controller_pd.IdealPDJointController


@configclass
class ImplicitJointControllerCfg(JointControllerBaseCfg):
    """Configuration for an implicit constriant based controller."""

    class_type: type = controller_pd.ImplicitJointController
    locked_at_zero_speed: bool = False


@configclass
class DelayedImplicitJointControllerCfg(ImplicitJointControllerCfg):
    """Configuration for an implicit controller with command delay."""

    class_type: type = controller_pd.DelayedImplicitJointController

    min_delay: int = 0
    """Minimum number of simulation steps to delay commands."""

    max_delay: int = 0
    """Maximum number of simulation steps to delay commands."""

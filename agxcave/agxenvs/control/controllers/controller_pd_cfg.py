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

    velocity_limit: float | None = None
    """Positive float indicating the max allowed speed in the joints.
    If None, no limit is applied."""

    velocity_limit_stiffness: float | None = None
    """Stiffness of constraint enforcing the velocity limit.

    If None, the stiffness is AGX default.
    If the controller is velocity based, the stiffness will be be the same as the actuator constraint.
    """


@configclass
class DelayedImplicitJointControllerCfg(ImplicitJointControllerCfg):
    """Configuration for an implicit controller with command delay."""

    class_type: type = controller_pd.DelayedImplicitJointController

    min_delay: int = 0
    """Minimum number of simulation steps to delay commands."""

    max_delay: int = 0
    """Maximum number of simulation steps to delay commands."""

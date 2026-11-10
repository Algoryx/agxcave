import math

from agxcave.agxenvs.utils.configclass import configclass

from . import controller_pd
from .controller_base_cfg import JointControllerBaseCfg


@configclass
class IdealPDJointControllerCfg(JointControllerBaseCfg):
    """Configuration for an ideal PD controller."""

    class_type: type = controller_pd.IdealPDJointController


@configclass
class ImplicitJointControllerCfg(JointControllerBaseCfg):
    """Configuration for an implicit constraint based controller."""

    class_type: type = controller_pd.ImplicitJointController
    locked_at_zero_speed: bool = False

    velocity_deadband: float = 0.0
    """Nonnegative finite velocity threshold (rad/s or m/s).

    Commands with magnitude at or below this threshold become zero before
    velocity limiting and coordinate conversion. Larger commands are unchanged.
    """

    effort_deadband: float = 0.0
    """Nonnegative finite effort threshold (Nm or N).

    Commands with magnitude at or below this threshold become zero. Larger
    commands are unchanged.
    """

    velocity_limit: float | None = None
    """Positive float indicating the max allowed speed in the joints.
    If None, no limit is applied."""

    velocity_limit_stiffness: float | None = None
    """Stiffness of constraint enforcing the velocity limit.

    If None, the stiffness is AGX default.
    If the controller is velocity based, the stiffness will be be the same as the actuator constraint.
    """

    def validate(self) -> None:
        super().validate()
        if not math.isfinite(self.velocity_deadband) or self.velocity_deadband < 0.0:
            raise ValueError("velocity_deadband must be finite and nonnegative")
        if not math.isfinite(self.effort_deadband) or self.effort_deadband < 0.0:
            raise ValueError("effort_deadband must be finite and nonnegative")
        if self.velocity_limit is not None and self.velocity_limit <= 0.0:
            raise ValueError("velocity_limit must be positive when specified")
        if self.velocity_limit_stiffness is not None and self.velocity_limit_stiffness <= 0.0:
            raise ValueError("velocity_limit_stiffness must be positive when specified")


@configclass
class DelayedImplicitJointControllerCfg(ImplicitJointControllerCfg):
    """Configuration for an implicit controller with command delay."""

    class_type: type = controller_pd.DelayedImplicitJointController

    delay: int = 0
    """Number of simulation steps to delay commands."""

    def validate(self) -> None:
        super().validate()
        if self.delay < 0:
            raise ValueError("delay must be non-negative")

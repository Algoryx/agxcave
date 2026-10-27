from typing import Literal

from agxcave.agxenvs.managers.action_manager import ActionTerm, ActionTermCfg
from agxcave.agxenvs.utils.configclass import MISSING, configclass

from . import binary_joint_actions, boom_tip_actions, joint_actions, task_space_actions, vehicle_actions
from .ik_methods_cfg import (
    BaseIKMethodCfg,
    BoomTipIKMethodCfg,
    DifferentialIKMethodCfg,
    PositionIKMethodCfg,
)

CommandType = Literal["position", "pose", "linear_velocity", "twist", "cylindrical_position", "cylindrical_velocity"]


@configclass
class JointActionCfg(ActionTermCfg):
    class_type: type[ActionTerm] = joint_actions.JointAction
    joint_names: tuple[str, ...] | None = None
    scale: float | dict[str, float] = 1.0
    offset: float | dict[str, float] = 0.0


@configclass
class JointPositionActionCfg(JointActionCfg):
    class_type: type[ActionTerm] = joint_actions.JointPositionAction


@configclass
class JointVelocityActionCfg(JointActionCfg):
    class_type: type[ActionTerm] = joint_actions.JointVelocityAction


@configclass
class JointEffortActionCfg(JointActionCfg):
    class_type: type[ActionTerm] = joint_actions.JointEffortAction


@configclass
class BinaryJointActionCfg(ActionTermCfg):
    class_type: type[ActionTerm] = binary_joint_actions.BinaryJointAction
    joint_names: tuple[str, ...] | None = None
    open_command: dict[str, float] = MISSING
    close_command: dict[str, float] = MISSING


@configclass
class BinaryJointPositionActionCfg(BinaryJointActionCfg):
    class_type: type[ActionTerm] = binary_joint_actions.BinaryJointPositionAction


@configclass
class VehicleActionCfg(ActionTermCfg):
    class_type: type[ActionTerm] = vehicle_actions.VehicleAction
    command_names: tuple[str, ...] = ("speed", "steering")
    scale: float | dict[str, float] = 1.0
    offset: float | dict[str, float] = 0.0


@configclass
class TaskSpaceActionCfg(ActionTermCfg):
    """Common configuration for task-space actions."""

    class_type: type[ActionTerm] = task_space_actions.TaskSpaceAction
    chain_name: str = MISSING
    """Name of the kinematic chain on ``asset_name`` used by this action."""

    scale: float | tuple[float, ...] = 1.0
    command_type: CommandType = MISSING

    use_relative_targets: bool = False
    """Use delta targets instead of absolute targets."""

    method: BaseIKMethodCfg = MISSING
    """Configuration for the inverse kinematics method used to compute joint targets."""

    def _validate_method(self, method: BaseIKMethodCfg, supported: tuple[type[BaseIKMethodCfg], ...]) -> None:
        if not isinstance(method, supported) or not any(
            issubclass(method.class_type, cfg_type.class_type) for cfg_type in supported
        ):
            names = ", ".join(cfg_type.__name__ for cfg_type in supported)
            raise ValueError(f"{type(self).__name__}.method must be one of: {names}.")


@configclass
class TaskSpacePositionActionCfg(TaskSpaceActionCfg):
    """Configuration for task-space position actions."""

    class_type: type[ActionTerm] = task_space_actions.TaskSpacePositionAction
    command_type = "position"
    constrain_orientation: bool = True
    """Hold orientation captured when processing each action; otherwise leave it unconstrained."""
    method: DifferentialIKMethodCfg | PositionIKMethodCfg = DifferentialIKMethodCfg()
    """Configuration for the inverse kinematics method used to compute joint targets.

    Use ``PositionIKMethodCfg`` to solve full inverse kinematics, or ``PositionDifferentialIKMethodCfg``
    to use differential inverse kinematics.
    """

    def __post_init__(self) -> None:
        self._validate_method(self.method, (DifferentialIKMethodCfg, PositionIKMethodCfg))
        if isinstance(self.method, PositionIKMethodCfg) and not self.constrain_orientation:
            raise ValueError("PositionIKMethodCfg requires constrain_orientation=True.")


@configclass
class TaskSpacePoseActionCfg(TaskSpaceActionCfg):
    """Configuration for task-space pose action."""

    class_type: type[ActionTerm] = task_space_actions.TaskSpacePoseAction
    command_type = "pose"
    method: DifferentialIKMethodCfg | PositionIKMethodCfg = DifferentialIKMethodCfg()
    """Configuration for the inverse kinematics method used to compute joint targets.

    Use ``PositionIKMethodCfg`` to solve full inverse kinematics, or ``PositionDifferentialIKMethodCfg``
    to use differential inverse kinematics.
    """

    def __post_init__(self) -> None:
        self._validate_method(self.method, (DifferentialIKMethodCfg, PositionIKMethodCfg))


@configclass
class TaskSpaceLinearVelocityActionCfg(TaskSpaceActionCfg):
    """Configuration for task-space linear velocity actions."""

    class_type: type[ActionTerm] = task_space_actions.TaskSpaceLinearVelocityAction
    command_type = "linear_velocity"
    constrain_orientation: bool = False
    """Constrain angular velocity to zero. This does not correct orientation drift.

    When False, orientation is unconstrained and may change during translation.
    """
    method: DifferentialIKMethodCfg = DifferentialIKMethodCfg()
    """Configuration for the inverse kinematics method used to compute joint targets."""

    def __post_init__(self) -> None:
        self._validate_method(self.method, (DifferentialIKMethodCfg,))
        if self.use_relative_targets:
            raise NotImplementedError("relative_targets is not supported for TaskSpaceLinearVelocityActionCfg.")


@configclass
class TaskSpaceTwistActionCfg(TaskSpaceActionCfg):
    """Configuration for task-space twist action.

    Target end-effector twist is translated to joint-wise target velocities."""

    class_type: type[ActionTerm] = task_space_actions.TaskSpaceTwistAction
    command_type = "twist"
    method: DifferentialIKMethodCfg = DifferentialIKMethodCfg()
    """Configuration for the inverse kinematics method used to compute joint targets."""

    def __post_init__(self):
        self._validate_method(self.method, (DifferentialIKMethodCfg,))
        if self.use_relative_targets:
            raise NotImplementedError("relative_targets is not supported for TaskSpaceTwistActionCfg.")


@configclass
class BoomTipPositionActionCfg(TaskSpaceActionCfg):
    """Command boom-tip position as ``[r, theta, z]`` (m, rad, m).

    ``theta`` targets ``slew_joint_name`` directly; IK solves tip radius and
    height using the remaining joints.
    """

    class_type: type[ActionTerm] = boom_tip_actions.BoomTipPositionAction
    command_type = "cylindrical_position"
    slew_joint_name: str = MISSING
    """Name of the base slew joint that defines the cylindrical reference and commanded theta position."""
    method: BoomTipIKMethodCfg = BoomTipIKMethodCfg()
    """Configuration for the inverse kinematics method used to compute joint targets."""

    def __post_init__(self) -> None:
        self._validate_method(self.method, (BoomTipIKMethodCfg,))


@configclass
class BoomTipVelocityActionCfg(TaskSpaceActionCfg):
    """Command boom-tip velocity as ``[r_dot, theta_dot, z_dot]`` (m/s, rad/s, m/s).

    ``theta_dot`` drives ``slew_joint_name`` directly; IK solves radial and
    vertical tip motion using the remaining joints.
    """

    class_type: type[ActionTerm] = boom_tip_actions.BoomTipVelocityAction
    command_type = "cylindrical_velocity"
    slew_joint_name: str = MISSING
    """Name of the base slew joint that defines the cylindrical reference and commanded theta velocity."""
    method: BoomTipIKMethodCfg = BoomTipIKMethodCfg()
    """Configuration for the inverse kinematics method used to compute joint targets."""

    def __post_init__(self) -> None:
        if self.use_relative_targets:
            raise NotImplementedError("relative_targets is not supported for BoomTipVelocityActionCfg.")
        self._validate_method(self.method, (BoomTipIKMethodCfg,))

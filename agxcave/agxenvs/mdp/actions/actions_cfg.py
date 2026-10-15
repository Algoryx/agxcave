from typing import Literal

from agxcave.agxenvs.managers.action_manager import ActionTerm, ActionTermCfg
from agxcave.agxenvs.utils.configclass import MISSING, configclass

from . import binary_joint_actions, boom_tip_actions, joint_actions, task_space_actions, vehicle_actions
from .ik_methods_cfg import (
    BaseIKMethodCfg,
    HybridPositionIKMethodCfg,
    HybridVelocityIKMethodCfg,
    DifferentialIKMethodCfg,
    PositionDifferentialIKMethodCfg,
    PositionIKMethodCfg,
    VelocityDifferentialIKMethodCfg,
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
    """Configuration for the inverse kinematics method used to compute joint targets.

    Use ``PositionIKMethodCfg`` to solve full inverse kinematics, or ``PositionDifferentialIKMethodCfg``
    to use differential inverse kinematics.
    """


@configclass
class TaskSpacePositionActionCfg(TaskSpaceActionCfg):
    """Configuration for task-space position actions."""

    class_type: type[ActionTerm] = task_space_actions.TaskSpacePositionAction
    command_type = "position"
    method: PositionIKMethodCfg | PositionDifferentialIKMethodCfg = PositionDifferentialIKMethodCfg()


@configclass
class TaskSpacePoseActionCfg(TaskSpaceActionCfg):
    """Configuration for task-space pose action."""

    class_type: type[ActionTerm] = task_space_actions.TaskSpacePoseAction
    command_type = "pose"
    method: PositionIKMethodCfg | PositionDifferentialIKMethodCfg = PositionDifferentialIKMethodCfg()

    def __post_init__(self) -> None:
        if isinstance(self.method, DifferentialIKMethodCfg) and set(self.method.task_space_components) != {
            "linear",
            "angular",
        }:
            raise ValueError(
                "TaskSpacePoseActionCfg does not support a differential IK method with "
                "task_space_components other than ('linear', 'angular') because pose actions command rotation."
            )


@configclass
class TaskSpaceLinearVelocityActionCfg(TaskSpaceActionCfg):
    """Configuration for task-space linear velocity actions.

    Target end-effector velocity is translated to joint-wise target velocities.
    """

    class_type: type[ActionTerm] = task_space_actions.TaskSpaceLinearVelocityAction
    command_type = "linear_velocity"
    method: VelocityDifferentialIKMethodCfg = VelocityDifferentialIKMethodCfg(task_space_components=("linear",))

    def __post_init__(self):
        if self.use_relative_targets:
            raise NotImplementedError("relative_targets is not supported for TaskSpaceLinearVelocityActionCfg.")


@configclass
class TaskSpaceTwistActionCfg(TaskSpaceActionCfg):
    """Configuration for task-space twist action.

    Target end-effector twist is translated to joint-wise target velocities."""

    class_type: type[ActionTerm] = task_space_actions.TaskSpaceTwistAction
    command_type = "twist"
    method: VelocityDifferentialIKMethodCfg = VelocityDifferentialIKMethodCfg()

    def __post_init__(self):
        if self.use_relative_targets:
            raise NotImplementedError("relative_targets is not supported for TaskSpaceTwistActionCfg.")
        if set(self.method.task_space_components) != {"linear", "angular"}:
            raise ValueError(
                "TaskSpaceTwistActionCfg does not support a differential IK method with "
                "task_space_components other than ('linear', 'angular') because twist actions command angular velocity."
            )


@configclass
class CylindricalTaskSpaceActionCfg(TaskSpaceActionCfg):
    """Configuration for cylindrical task-space position actions.

    Commands are ``[r, θ, z]`` in the frame of the first attachment of
    ``cylindrical_origin_joint_name``, where θ is in radians.
    """

    class_type: type[ActionTerm] = task_space_actions.CylindricalTaskSpaceAction
    command_type = "cylindrical_position"
    cylindrical_origin_joint_name: str = MISSING
    """Joint whose selected attachment defines the cylindrical coordinate frame."""
    cylindrical_origin_attachment_index: Literal[0, 1] = 0
    """Index of the attachment defining the cylindrical coordinate frame."""
    method: PositionDifferentialIKMethodCfg = PositionDifferentialIKMethodCfg(
        task_space_components=("linear",),
    )

    def __post_init__(self):
        if self.method.task_space_components != ("linear",):
            raise NotImplementedError("CylindricalTaskSpaceActionCfg supports only task_space_components=('linear',).")


@configclass
class BoomTipVelocityActionCfg(TaskSpaceActionCfg):
    """Configuration for cylindrical task-space velocity actions.

    Commands are ``[r_dot, theta_dot, z_dot]``. Radial direction follows the
    current FK tip position; ``theta_dot`` directly drives the slew joint in
    radians per second.
    """

    class_type: type[ActionTerm] = boom_tip_actions.BoomTipVelocityAction
    command_type = "cylindrical_velocity"
    cylindrical_origin_joint_name: str = MISSING
    """Joint whose selected attachment defines the cylindrical origin and vertical axis."""
    cylindrical_origin_attachment_index: Literal[0, 1] = 0
    """Index of the attachment defining the cylindrical origin and vertical axis."""
    theta_joint_name: str = MISSING
    """Joint driven directly by the theta velocity command."""
    method: HybridVelocityIKMethodCfg = HybridVelocityIKMethodCfg(task_space_components=("linear",))

    def __post_init__(self) -> None:
        if self.use_relative_targets:
            raise NotImplementedError("relative_targets is not supported for BoomTipVelocityActionCfg.")
        if self.method.task_space_components != ("linear",):
            raise NotImplementedError("BoomTipVelocityActionCfg supports only task_space_components=('linear',).")


@configclass
class BoomTipPositionActionCfg(TaskSpaceActionCfg):
    """Configuration for cylindrical boom-tip position actions.

    Commands are ``[r, theta, z]``, where ``theta`` directly targets
    ``theta_joint_name``. FK at that joint target determines radial direction.
    """

    class_type: type[ActionTerm] = boom_tip_actions.BoomTipPositionAction
    command_type = "cylindrical_position"
    cylindrical_origin_joint_name: str = MISSING
    """Joint whose selected attachment defines the cylindrical origin and vertical axis."""
    cylindrical_origin_attachment_index: Literal[0, 1] = 0
    """Index of the attachment defining the cylindrical origin and vertical axis."""
    theta_joint_name: str = MISSING
    """Joint driven directly by the theta position command."""
    method: HybridPositionIKMethodCfg = HybridPositionIKMethodCfg(task_space_components=("linear",))

    def __post_init__(self) -> None:
        if self.method.task_space_components != ("linear",):
            raise NotImplementedError("BoomTipPositionActionCfg supports only task_space_components=('linear',).")

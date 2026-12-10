from typing import Literal

from agxcave.agxenvs.managers.action_manager import ActionTerm, ActionTermCfg
from agxcave.agxenvs.utils.agx_math import AgxPose, AgxTwist
from agxcave.agxenvs.utils.configclass import MISSING, configclass

from . import binary_joint_actions, boom_tip_actions, joint_actions, task_space_actions, vehicle_actions
from .boom_tip_actions import BoomTipPositionTarget, BoomTipVelocityTarget
from .ik_methods_cfg import (
    BaseIKMethodCfg,
    BoomTipIKMethodCfg,
    DifferentialIKMethodCfg,
    PositionIKMethodCfg,
)

CommandType = Literal["position", "pose", "linear_velocity", "twist", "cylindrical_position", "cylindrical_velocity"]
TiltFrame = Literal["ee", "base", "heading"]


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
class TaskSpaceActionCfg[TargetT](ActionTermCfg):
    """Common configuration for task-space actions."""

    class_type: type[task_space_actions.TaskSpaceAction[TargetT]] = task_space_actions.TaskSpaceAction
    chain_name: str = MISSING
    """Name of the kinematic chain on ``asset_name`` used by this action."""

    scale: float | tuple[float, ...] = 1.0
    command_type: CommandType = MISSING

    use_relative_targets: bool = False
    """Use delta targets instead of absolute targets."""

    method: BaseIKMethodCfg[TargetT] = MISSING
    """Configuration for the inverse kinematics method used to compute joint targets."""


@configclass
class TaskSpacePositionActionCfg(TaskSpaceActionCfg[AgxPose]):
    """Configuration for task-space position actions."""

    class_type: type[task_space_actions.TaskSpacePositionAction] = task_space_actions.TaskSpacePositionAction
    command_type = "position"
    constrain_orientation: bool = True
    """Hold orientation captured when processing each action; otherwise leave it unconstrained."""
    method: DifferentialIKMethodCfg[AgxPose] | PositionIKMethodCfg = DifferentialIKMethodCfg()
    """Configuration for the inverse kinematics method used to compute joint targets.

    Use ``PositionIKMethodCfg`` to solve full inverse kinematics, or ``DifferentialIKMethodCfg``
    to use differential inverse kinematics.
    """

    def __post_init__(self) -> None:
        self.method.validate_objective(self.class_type.select_ik_objective(self.constrain_orientation))


@configclass
class TaskSpacePoseActionCfg(TaskSpaceActionCfg[AgxPose]):
    """Configuration for task-space pose action."""

    class_type: type[task_space_actions.TaskSpacePoseAction] = task_space_actions.TaskSpacePoseAction
    command_type = "pose"
    method: DifferentialIKMethodCfg[AgxPose] | PositionIKMethodCfg = DifferentialIKMethodCfg()
    """Configuration for the inverse kinematics method used to compute joint targets.

    Use ``PositionIKMethodCfg`` to solve full inverse kinematics, or ``DifferentialIKMethodCfg``
    to use differential inverse kinematics.
    """
    # TODO: Analyse further. The rotations assume that the end effector's z axis points out of the last
    # joint, along the tool (as on the GoFa): rot_z then turns the tool about its own axis, and "base" and
    # "heading" tilt that axis. With a gripper mounted at another orientation they are other motions. And
    # in "ee", the tilt directions follow the gripper's x and y: on the GoFa (tool down) rot_x tilts the
    # other way than in "base".
    # Possible solution: give the end effector's orientation relative to the last joint (z out of it, and
    # a reference for x or y) and define the rotations from that.
    tilt_frame: TiltFrame = "ee"
    """Axes of the relative rot_x and rot_y: "ee": the end effector's x and y; "base": the chain base
    frame's x and y; "heading": the base frame's x and y turned about z by the chain's first joint (the
    way the robot faces). rot_z is always about the end effector's own z axis. The rotations are about
    the end effector's origin. "base" and "heading" need use_relative_targets.
    """

    def __post_init__(self) -> None:
        self.method.validate_objective(self.class_type.IK_OBJECTIVE)
        if self.tilt_frame != "ee" and not self.use_relative_targets:
            raise ValueError(f"tilt_frame {self.tilt_frame!r} needs use_relative_targets.")


@configclass
class TaskSpaceLinearVelocityActionCfg(TaskSpaceActionCfg[AgxTwist]):
    """Configuration for task-space linear velocity actions."""

    class_type: type[task_space_actions.TaskSpaceLinearVelocityAction] = (
        task_space_actions.TaskSpaceLinearVelocityAction
    )
    command_type = "linear_velocity"
    constrain_orientation: bool = True
    """Constrain angular velocity to zero. This does not correct orientation drift.

    When False, orientation is unconstrained and may change during translation.
    """
    method: DifferentialIKMethodCfg[AgxTwist] = DifferentialIKMethodCfg()
    """Configuration for the inverse kinematics method used to compute joint targets."""

    def __post_init__(self) -> None:
        self.method.validate_objective(self.class_type.select_ik_objective(self.constrain_orientation))
        if self.use_relative_targets:
            raise NotImplementedError("relative_targets is not supported for TaskSpaceLinearVelocityActionCfg.")


@configclass
class TaskSpaceTwistActionCfg(TaskSpaceActionCfg[AgxTwist]):
    """Configuration for task-space twist action.

    Target end-effector twist is translated to joint-wise target velocities.
    """

    class_type: type[task_space_actions.TaskSpaceTwistAction] = task_space_actions.TaskSpaceTwistAction
    command_type = "twist"
    method: DifferentialIKMethodCfg[AgxTwist] = DifferentialIKMethodCfg()
    """Configuration for the inverse kinematics method used to compute joint targets."""

    def __post_init__(self):
        self.method.validate_objective(self.class_type.IK_OBJECTIVE)
        if self.use_relative_targets:
            raise NotImplementedError("relative_targets is not supported for TaskSpaceTwistActionCfg.")


@configclass
class BoomTipPositionActionCfg(TaskSpaceActionCfg[BoomTipPositionTarget]):
    """Command boom-tip position as ``[r, theta, z]`` (m, rad, m).

    ``theta`` targets ``slew_joint_name`` directly; IK solves tip radius and
    height using the remaining joints.
    """

    class_type: type[boom_tip_actions.BoomTipPositionAction] = boom_tip_actions.BoomTipPositionAction
    command_type = "cylindrical_position"
    slew_joint_name: str = MISSING
    """Name of the base slew joint that defines the cylindrical reference and commanded theta position."""
    method: BoomTipIKMethodCfg[BoomTipPositionTarget] = BoomTipIKMethodCfg()
    """Configuration for the inverse kinematics method used to compute joint targets."""

    def __post_init__(self) -> None:
        self.method.validate_objective(self.class_type.IK_OBJECTIVE)


@configclass
class BoomTipVelocityActionCfg(TaskSpaceActionCfg[BoomTipVelocityTarget]):
    """Command boom-tip velocity as ``[r_dot, theta_dot, z_dot]`` (m/s, rad/s, m/s).

    ``theta_dot`` drives ``slew_joint_name`` directly; IK solves radial and
    vertical tip motion using the remaining joints.
    """

    class_type: type[boom_tip_actions.BoomTipVelocityAction] = boom_tip_actions.BoomTipVelocityAction
    command_type = "cylindrical_velocity"
    slew_joint_name: str = MISSING
    """Name of the base slew joint that defines the cylindrical reference and commanded theta velocity."""
    method: BoomTipIKMethodCfg[BoomTipVelocityTarget] = BoomTipIKMethodCfg()
    """Configuration for the inverse kinematics method used to compute joint targets."""

    def __post_init__(self) -> None:
        self.method.validate_objective(self.class_type.IK_OBJECTIVE)
        if self.use_relative_targets:
            raise NotImplementedError("relative_targets is not supported for BoomTipVelocityActionCfg.")

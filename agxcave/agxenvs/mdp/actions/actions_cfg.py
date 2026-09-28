from typing import Literal

from agxcave.agxenvs.managers.action_manager import ActionTerm, ActionTermCfg
from agxcave.agxenvs.utils.agx_math import AgxPose, AgxTwist
from agxcave.agxenvs.utils.configclass import MISSING, configclass

from . import binary_joint_actions, joint_actions, task_space_actions, vehicle_actions
from .ik_methods_cfg import (
    BaseIKMethodCfg,
    PositionDifferentialIKMethodCfg,
    PositionIKMethodCfg,
    VelocityDifferentialIKMethodCfg,
)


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

    class_type: type[ActionTerm] = task_space_actions.TaskSpaceAction
    chain_name: str = MISSING
    """Name of the kinematic chain on ``asset_name`` used by this action."""

    scale: float | tuple[float, ...] = 1.0
    command_type: Literal["position", "pose", "linear_velocity", "twist"] = MISSING

    use_relative_targets: bool = False
    """Use delta targets instead of absolute targets."""

    method: BaseIKMethodCfg[TargetT] = MISSING
    """Configuration for the inverse kinematics method used to compute joint targets.

    Use ``PositionIKMethodCfg`` to solve full inverse kinematics, or ``PositionDifferentialIKMethodCfg``
    to use differential inverse kinematics.
    """


@configclass
class TaskSpacePositionActionCfg(TaskSpaceActionCfg[AgxPose]):
    """Configuration for task-space position actions."""

    class_type: type[ActionTerm] = task_space_actions.TaskSpacePositionAction
    command_type = "position"
    method: PositionIKMethodCfg | PositionDifferentialIKMethodCfg = PositionDifferentialIKMethodCfg()


@configclass
class TaskSpacePoseActionCfg(TaskSpaceActionCfg[AgxPose]):
    """Configuration for task-space pose action."""

    class_type: type[ActionTerm] = task_space_actions.TaskSpacePoseAction
    command_type = "pose"
    method: PositionIKMethodCfg | PositionDifferentialIKMethodCfg = PositionDifferentialIKMethodCfg()


@configclass
class TaskSpaceLinearVelocityActionCfg(TaskSpaceActionCfg[AgxTwist]):
    """Configuration for task-space linear velocity actions.

    Target end-effector velocity is translated to joint-wise target velocities.
    """

    class_type: type[ActionTerm] = task_space_actions.TaskSpaceLinearVelocityAction
    command_type = "linear_velocity"
    method: VelocityDifferentialIKMethodCfg = VelocityDifferentialIKMethodCfg()

    def __post_init__(self):
        if self.use_relative_targets:
            raise NotImplementedError("relative_targets is not supported for TaskSpaceLinearVelocityActionCfg.")


@configclass
class TaskSpaceTwistActionCfg(TaskSpaceActionCfg[AgxTwist]):
    """Configuration for task-space twist action.

    Target end-effector twist is translated to joint-wise target velocities."""

    class_type: type[ActionTerm] = task_space_actions.TaskSpaceTwistAction
    command_type = "twist"
    method: VelocityDifferentialIKMethodCfg = VelocityDifferentialIKMethodCfg()

    def __post_init__(self):
        if self.use_relative_targets:
            raise NotImplementedError("relative_targets is not supported for TaskSpaceTwistActionCfg.")

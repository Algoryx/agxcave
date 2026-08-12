from typing import Literal

from agxcave.agxenvs.utils.configclass import MISSING, configclass
from agxcave.agxenvs.managers.action_manager import ActionTerm, ActionTermCfg

from . import joint_actions
from . import binary_joint_actions
from . import vehicle_actions
from . import task_space_actions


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
    command_type: Literal["position", "pose"] = MISSING

    use_relative_targets: bool = False
    """Use delta targets instead of absolute targets."""

    method: Literal["ik", "differential_ik"] = "ik"


@configclass
class TaskSpacePositionActionCfg(TaskSpaceActionCfg):
    """Configuration for task-space position actions."""

    class_type: type[ActionTerm] = task_space_actions.TaskSpacePositionAction
    command_type = "position"


@configclass
class TaskSpacePoseActionCfg(TaskSpaceActionCfg):
    """Configuration for task-space pose action."""

    class_type: type[ActionTerm] = task_space_actions.TaskSpacePoseAction
    command_type = "pose"

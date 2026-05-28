from pathlib import Path
from typing import ClassVar, Literal

from agxcave.agxenvs.assets import ArticulationCfg
from agxcave.agxenvs.assets.GoFa import GoFa
from agxcave.agxenvs.assets.openplx_cfg import OpenplxCfg, RoboticsReadMode
from agxcave.agxenvs.control.controllers import (
    IdealPDJointControllerCfg,
    ImplicitJointControllerCfg,
)
from agxcave.agxenvs.utils.configclass import configclass


GoFaControlModels = Literal[
    "GoFaNoToolTorqueControl",
    "GoFaNoToolVelocityControl",
    "GoFaWideGapParallelGripperTorqueControl",
    "GoFaWideGapParallelGripperVelocityControl",
    "GoFaThinGapParallelGripperTorqueControl",
    "GoFaThinGapParallelGripperVelocityControl",
]
GoFaControlMode = Literal["position", "velocity", "torque"]
GoFaToolVersion = Literal["none", "wide_gap_parallel_gripper", "thin_gap_parallel_gripper"]
GoFaPositionControllerMode = Literal["velocity_pd", "torque_pd"]


MODEL_FILES: dict[GoFaControlModels, Path] = {
    "GoFaNoToolTorqueControl": Path("models/gofa_no_tool_torque_control.openplx"),
    "GoFaNoToolVelocityControl": Path("models/gofa_no_tool_velocity_control.openplx"),
    "GoFaWideGapParallelGripperTorqueControl": Path("models/gofa_parallel_grippers_wide_gap_torque_control.openplx"),
    "GoFaWideGapParallelGripperVelocityControl": Path(
        "models/gofa_parallel_grippers_wide_gap_velocity_control.openplx"
    ),
    "GoFaThinGapParallelGripperTorqueControl": Path("models/gofa_parallel_grippers_thin_gap_torque_control.openplx"),
    "GoFaThinGapParallelGripperVelocityControl": Path(
        "models/gofa_parallel_grippers_thin_gap_velocity_control.openplx"
    ),
}

ARM_JOINT_NAMES: tuple[str, ...] = (
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
)
GRIPPER_JOINT_NAME = "tool.joint_left_finger"
READY_JOINT_POS = {
    "joint1": 0.0,
    "joint2": -0.7853981633974483,
    "joint3": 1.0471975511965976,
    "joint4": 0.0,
    "joint5": 0.7853981633974483,
    "joint6": 1.5707963267948966,
}
Q_READY: tuple[float, ...] = (
    0.0,
    -0.7853981633974483,
    1.0471975511965976,
    0.0,
    0.7853981633974483,
    1.5707963267948966,
)


def _resolve_model_name(
    control_mode: GoFaControlMode,
    tool_version: GoFaToolVersion,
    position_controller_mode: GoFaPositionControllerMode,
) -> GoFaControlModels:
    actuator_mode = "torque" if control_mode == "torque" else "velocity"
    if control_mode == "position" and position_controller_mode == "torque_pd":
        actuator_mode = "torque"

    if tool_version == "none":
        if actuator_mode == "torque":
            return "GoFaNoToolTorqueControl"
        return "GoFaNoToolVelocityControl"
    if tool_version == "wide_gap_parallel_gripper":
        if actuator_mode == "torque":
            return "GoFaWideGapParallelGripperTorqueControl"
        return "GoFaWideGapParallelGripperVelocityControl"
    if actuator_mode == "torque":
        return "GoFaThinGapParallelGripperTorqueControl"
    return "GoFaThinGapParallelGripperVelocityControl"


@configclass
class GoFaCfg(ArticulationCfg):
    class_type: ClassVar[type[GoFa]] = GoFa

    plx_model_name: GoFaControlModels = "GoFaNoToolVelocityControl"
    control_mode: GoFaControlMode = "position"
    tool_version: GoFaToolVersion = "none"
    position_controller_mode: GoFaPositionControllerMode = "velocity_pd"
    joint_names: tuple[str, ...] = ARM_JOINT_NAMES
    ee_body_name: str = "tool0"
    ee_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    has_tool: bool = False
    gripper_joint_name: str = GRIPPER_JOINT_NAME
    q_ready: tuple[float, ...] = Q_READY

    plx_cfg: OpenplxCfg = OpenplxCfg(
        bundle_name="gofa",
        signal_interface_name="signal_interface",
        read_mode=RoboticsReadMode(),
    )

    init_state: ArticulationCfg.InitialStateCfg = ArticulationCfg.InitialStateCfg(
        joint_pos=READY_JOINT_POS.copy()
    )

    controllers: dict = {}

    def configure(
        self,
        *,
        control_mode: GoFaControlMode | None = None,
        tool_version: GoFaToolVersion | None = None,
        position_controller_mode: GoFaPositionControllerMode | None = None,
    ) -> None:
        if control_mode is not None:
            self.control_mode = control_mode
        if tool_version is not None:
            self.tool_version = tool_version
        if position_controller_mode is not None:
            self.position_controller_mode = position_controller_mode

        self.set_model(
            _resolve_model_name(
                self.control_mode,
                self.tool_version,
                self.position_controller_mode,
            )
        )
        self._configure_joints()
        self._configure_controllers()

    def set_model(self, model_name: GoFaControlModels) -> None:
        self.plx_model_name = model_name
        self.plx_cfg.model_path = Path(__file__).parent / MODEL_FILES[model_name]

        if "ParallelGripper" in model_name:
            self.has_tool = True
            self.ee_body_name = "tool.gripper_module"
            self.ee_offset = (0.0, 0.0, 0.05)
        else:
            self.has_tool = False
            self.ee_body_name = "tool0"
            self.ee_offset = (0.0, 0.0, 0.0)

    def _configure_joints(self) -> None:
        self.joint_names = ARM_JOINT_NAMES
        self.init_state.joint_pos = READY_JOINT_POS.copy()

        if self.has_tool:
            self.joint_names = (*self.joint_names, self.gripper_joint_name)
            self.init_state.joint_pos[self.gripper_joint_name] = 0.0

    def _controller_cfg(self, *, gripper: bool = False):
        if self.control_mode == "velocity":
            return ImplicitJointControllerCfg(stiffness=None, damping=None)
        if self.control_mode == "torque":
            return ImplicitJointControllerCfg(stiffness=None, damping=None)

        if self.position_controller_mode == "torque_pd":
            if gripper:
                return IdealPDJointControllerCfg(stiffness=300.0, damping=40.0)
            return IdealPDJointControllerCfg(stiffness=200.0, damping=50.0)

        if gripper:
            return IdealPDJointControllerCfg(stiffness=8.0, damping=1.5)
        return IdealPDJointControllerCfg(stiffness=6.0, damping=1.5)

    def _configure_controllers(self) -> None:
        self.controllers = {name: self._controller_cfg() for name in ARM_JOINT_NAMES}
        if self.has_tool:
            self.controllers[self.gripper_joint_name] = self._controller_cfg(gripper=True)

    def __post_init__(self) -> None:
        self.configure(
            control_mode=self.control_mode,
            tool_version=self.tool_version,
            position_controller_mode=self.position_controller_mode,
        )


GOFA_CFG = GoFaCfg()
"""Configuration for the ABB GoFa CRB 15000 articulation."""

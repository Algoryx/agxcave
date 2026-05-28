from pathlib import Path
from typing import ClassVar, Literal

from agxcave.agxenvs.assets import ArticulationCfg
from agxcave.agxenvs.assets.GoFa import GoFa
from agxcave.agxenvs.assets.openplx_cfg import OpenplxCfg, RoboticsReadMode
from agxcave.agxenvs.control.controllers import ImplicitJointControllerCfg
from agxcave.agxenvs.utils.configclass import configclass


GoFaControlModels = Literal[
    "GoFaNoToolTorqueControl",
    "GoFaNoToolVelocityControl",
    "GoFaWideGapParallelGripperTorqueControl",
    "GoFaWideGapParallelGripperVelocityControl",
    "GoFaThinGapParallelGripperTorqueControl",
    "GoFaThinGapParallelGripperVelocityControl",
]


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


@configclass
class GoFaCfg(ArticulationCfg):
    class_type: ClassVar[type[GoFa]] = GoFa

    plx_model_name: GoFaControlModels = "GoFaNoToolVelocityControl"
    joint_names: tuple[str, ...] = (
        "joint1",
        "joint2",
        "joint3",
        "joint4",
        "joint5",
        "joint6",
    )
    ee_body_name: str = "tool0"
    ee_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    has_tool: bool = False

    plx_cfg: OpenplxCfg = OpenplxCfg(
        bundle_name="gofa",
        signal_interface_name="signal_interface",
        read_mode=RoboticsReadMode(),
    )

    init_state: ArticulationCfg.InitialStateCfg = ArticulationCfg.InitialStateCfg(
        joint_pos={
            "joint1": 0.0,
            "joint2": -0.7853981633974483,
            "joint3": 1.0471975511965976,
            "joint4": 0.0,
            "joint5": 0.7853981633974483,
            "joint6": 1.5707963267948966,
        }
    )

    controllers: dict = {
        "joint1": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
        "joint2": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
        "joint3": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
        "joint4": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
        "joint5": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
        "joint6": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
    }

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

    def __post_init__(self) -> None:
        self.set_model(self.plx_model_name)


GOFA_CFG = GoFaCfg()
"""Configuration for the ABB GoFa CRB 15000 articulation."""

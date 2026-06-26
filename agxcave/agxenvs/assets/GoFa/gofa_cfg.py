from pathlib import Path
from typing import ClassVar, Literal

from agxcave.agxenvs.assets import ArticulationCfg, KinematicChainCfg
from agxcave.agxenvs.assets.GoFa import GoFa
from agxcave.agxenvs.assets.openplx_cfg import OpenplxCfg, RoboticsReadMode
from agxcave.agxenvs.control.controllers import ImplicitJointControllerCfg
from agxcave.agxenvs.utils.configclass import configclass


GoFaControlModels = Literal[
    "GoFaNoToolPositionControl",
    "GoFaNoToolTorqueControl",
    "GoFaNoToolVelocityControl",
    "GoFaWideGapParallelGripperPositionControl",
    "GoFaWideGapParallelGripperTorqueControl",
    "GoFaWideGapParallelGripperVelocityControl",
    "GoFaThinGapParallelGripperPositionControl",
    "GoFaThinGapParallelGripperTorqueControl",
    "GoFaThinGapParallelGripperVelocityControl",
]


CHAIN_WITH_TOOL = KinematicChainCfg(
    base_body="base_link",
    end_body="tool.gripper_module",
)


CHAIN_NO_TOOL = KinematicChainCfg(
    base_body="base_link",
    end_body="tool0",
)


@configclass
class GoFaCfg(ArticulationCfg):
    class_type: ClassVar[type[GoFa]] = GoFa

    model_name: GoFaControlModels = "GoFaWideGapParallelGripperPositionControl"

    reference_body_name: str = "base_link"
    ee_frame_name: str = "tool.gripper_module.ee_frame"

    joint_names: tuple[str, ...] = (
        "joint1",
        "joint2",
        "joint3",
        "joint4",
        "joint5",
        "joint6",
        "tool.joint_left_finger",
    )

    plx_cfg: OpenplxCfg = OpenplxCfg(
        bundle_name="gofa",
        model_path=Path(__file__).parent / Path("models/gofa_variants.openplx"),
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
        "tool.joint_left_finger": ImplicitJointControllerCfg(stiffness=1e6, damping=1e5),
    }

    kinematic_chain = CHAIN_WITH_TOOL


GOFA_WIDE_GRIPPER_CFG = GoFaCfg()
"""Configuration for the ABB GoFa CRB 15000 articulation."""

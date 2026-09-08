from pathlib import Path
from typing import Literal

from agxcave.agxenvs.assets import ArticulationCfg, KinematicChainCfg
from agxcave.agxenvs.assets.openplx_load_cfg import OpenPLXArticulationCfg, RoboticsReadMode
from agxcave.agxenvs.control.controllers import ImplicitJointControllerCfg

GoFaWithGripperControlModels = Literal[
    "GoFa5WithSchunkEGPCThinFingerPadAndPositionControl",
    "GoFa5WithSchunkEGPCThinFingerPadAndTorqueControl",
    "GoFa5WithSchunkEGPCThinFingerPadAndVelocityControl",
    "GoFa5WithSchunkEGPCThickFingerPadAndPositionControl",
    "GoFa5WithSchunkEGPCThickFingerPadAndTorqueControl",
    "GoFa5WithSchunkEGPCThickFingerPadAndVelocityControl",
    "GoFa5WithSchunkEGU60AndPositionControl",
    "GoFa5WithSchunkEGU60AndVelocityControl",
    "GoFa5WithSchunkEGU60AndTorqueControl",
    "GoFa12WithSchunkEGPCThinFingerPadAndPositionControl",
    "GoFa12WithSchunkEGPCThinFingerPadAndTorqueControl",
    "GoFa12WithSchunkEGPCThinFingerPadAndVelocityControl",
    "GoFa12WithSchunkEGPCThickFingerPadAndPositionControl",
    "GoFa12WithSchunkEGPCThickFingerPadAndTorqueControl",
    "GoFa12WithSchunkEGPCThickFingerPadAndVelocityControl",
    "GoFa12WithSchunkEGU60AndPositionControl",
    "GoFa12WithSchunkEGU60AndVelocityControl",
    "GoFa12WithSchunkEGU60AndTorqueControl",
]

GOFA_DEFAULT_JOINT_POSITIONS = {
    "joint1": 0.0,
    "joint2": -0.7853981633974483,
    "joint3": 1.0471975511965976,
    "joint4": 0.0,
    "joint5": 0.7853981633974483,
    "joint6": 1.5707963267948966,
}

GOFA_BUNDLE_DEPENDENCY_PATHS = (
    Path(__file__).resolve().parents[1] / "grippers/schunk_EGP_C",
    Path(__file__).resolve().parents[1] / "grippers/schunk_EGU_60",
)


def make_gofa_with_gripper_cfg(
    model_name: GoFaWithGripperControlModels,
    gofa_variant: int,
    tool_joint_name: str,
    end_body: str,
    ee_frame_name: str,
    tool_default_position: float,
) -> ArticulationCfg:
    return ArticulationCfg(
        reference_body_name="base_link",
        ee_frame_name=ee_frame_name,
        joint_names=(
            "joint1",
            "joint2",
            "joint3",
            "joint4",
            "joint5",
            "joint6",
            tool_joint_name,
        ),
        plx_cfg=OpenPLXArticulationCfg(
            bundle_name="gofa",
            model_name=model_name,
            model_path=Path(__file__).parent / Path(f"models/gofa_{gofa_variant}_variants.openplx"),
            signal_interface_name="signal_interface",
            read_mode=RoboticsReadMode(),
            additional_bundle_paths=GOFA_BUNDLE_DEPENDENCY_PATHS,
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos={
                **GOFA_DEFAULT_JOINT_POSITIONS,
                tool_joint_name: tool_default_position,
            }
        ),
        controllers={
            "joint1": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
            "joint2": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
            "joint3": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
            "joint4": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
            "joint5": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
            "joint6": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
            tool_joint_name: ImplicitJointControllerCfg(stiffness=1e6, damping=1e5),
        },
        kinematic_chains={
            "arm": KinematicChainCfg(
                base_body="base_link",
                end_body=end_body,
                ee_frame_name=ee_frame_name,
            ),
        },
    )


GOFA_5_SCHUNK_EGPC_THIN_FINGER_PAD_CFG = make_gofa_with_gripper_cfg(
    model_name="GoFa12WithSchunkEGPCThinFingerPadAndPositionControl",
    gofa_variant=5,
    tool_joint_name="tool.joint_left_finger",
    end_body="tool.gripper_module",
    ee_frame_name="tool.gripper_module.ee_frame",
    tool_default_position=0.02,
)
"""Configuration for the ABB GoFa CRB 15000 with the Schunk EGP-C  with thin finger pads."""

GOFA_12_SCHUNK_EGU_60_CFG = make_gofa_with_gripper_cfg(
    model_name="GoFa12WithSchunkEGU60AndPositionControl",
    gofa_variant=12,
    tool_joint_name="tool.finger_joint_1",
    end_body="tool.gripper_house",
    ee_frame_name="tool.gripper_house.ee_frame",
    tool_default_position=0.06,
)

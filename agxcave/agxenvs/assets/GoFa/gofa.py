from pathlib import Path
from typing import Literal, Sequence

from agxcave.agxenvs.assets import ArticulationCfg, KinematicChainCfg
from agxcave.agxenvs.assets.openplx_cfg import OpenPLXArticulationCfg, RoboticsReadMode
from agxcave.agxenvs.control.controllers import ImplicitJointControllerCfg

GoFaWithGripperControlModels = Literal[
    "GoFaWithSchunkEGPCThinFingerPadPositionControl",
    "GoFaWithSchunkEGPCThinFingerPadTorqueControl",
    "GoFaWithSchunkEGPCThinFingerPadVelocityControl",
    "GoFaWithSchunkEGPCThickFingerPadPositionControl",
    "GoFaWithSchunkEGPCThickFingerPadTorqueControl",
    "GoFaWithSchunkEGPCThickFingerPadVelocityControl",
]

GOFA_DEFAULT_JOINT_POSITIONS = {
    "joint1": 0.0,
    "joint2": -0.7853981633974483,
    "joint3": 1.0471975511965976,
    "joint4": 0.0,
    "joint5": 0.7853981633974483,
    "joint6": 1.5707963267948966,
    "tool.joint_left_finger": 0.02,
}

SCHUNK_EGPC_BUNDLE_PATH = (Path(__file__).resolve().parents[1] / "Grippers/schunk_EGP_C",)


def make_gofa_with_gripper_cfg(
    model_name: GoFaWithGripperControlModels, additional_bundle_paths: Sequence[Path]
) -> ArticulationCfg:
    return ArticulationCfg(
        model_name=model_name,
        reference_body_name="base_link",
        ee_frame_name="tool.gripper_module.ee_frame",
        joint_names=(
            "joint1",
            "joint2",
            "joint3",
            "joint4",
            "joint5",
            "joint6",
            "tool.joint_left_finger",
        ),
        plx_cfg=OpenPLXArticulationCfg(
            bundle_name="gofa",
            model_path=Path(__file__).parent / Path("models/gofa_variants.openplx"),
            signal_interface_name="signal_interface",
            read_mode=RoboticsReadMode(),
            additional_bundle_paths=additional_bundle_paths,
        ),
        init_state=ArticulationCfg.InitialStateCfg(joint_pos=GOFA_DEFAULT_JOINT_POSITIONS),
        controllers={
            "joint1": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
            "joint2": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
            "joint3": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
            "joint4": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
            "joint5": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
            "joint6": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
            "tool.joint_left_finger": ImplicitJointControllerCfg(stiffness=1e6, damping=1e5),
        },
        kinematic_chains={
            "arm": KinematicChainCfg(
                base_body="base_link",
                end_body="tool.gripper_module",
                ee_frame_name="tool.gripper_module.ee_frame",
            ),
        },
    )


GOFA_SCHUNK_EGPC_THIN_FINGER_PAD_CFG = make_gofa_with_gripper_cfg(
    "GoFaWithSchunkEGPCThinFingerPadPositionControl", SCHUNK_EGPC_BUNDLE_PATH
)
"""Configuration for the ABB GoFa CRB 15000 with the Schunk EGP-C thin finger pad."""

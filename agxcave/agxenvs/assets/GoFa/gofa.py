from pathlib import Path
from typing import Literal

from agxcave.agxenvs.assets import ArticulationCfg, KinematicChainCfg
from agxcave.agxenvs.assets.openplx_load_cfg import OpenPLXArticulationCfg, Physics3DReadMode
from agxcave.agxenvs.control.controllers import ImplicitJointControllerCfg

GoFaWithGripperControlModels = Literal[
    "GoFa5WithSchunkEGPCFinger2AndPositionControl",
    "GoFa5WithSchunkEGPCFinger2AndTorqueControl",
    "GoFa5WithSchunkEGPCFinger2AndVelocityControl",
    "GoFa5WithSchunkEGPCFinger1AndPositionControl",
    "GoFa5WithSchunkEGPCFinger1AndTorqueControl",
    "GoFa5WithSchunkEGPCFinger1AndVelocityControl",
    "GoFa5WithSchunkEGU60AndPositionControl",
    "GoFa5WithSchunkEGU60AndVelocityControl",
    "GoFa5WithSchunkEGU60AndTorqueControl",
    "GoFa12WithSchunkEGPCFinger2AndPositionControl",
    "GoFa12WithSchunkEGPCFinger2AndTorqueControl",
    "GoFa12WithSchunkEGPCFinger2AndVelocityControl",
    "GoFa12WithSchunkEGPCFinger1AndPositionControl",
    "GoFa12WithSchunkEGPCFinger1AndTorqueControl",
    "GoFa12WithSchunkEGPCFinger1AndVelocityControl",
    "GoFa12WithSchunkEGU60AndPositionControl",
    "GoFa12WithSchunkEGU60AndVelocityControl",
    "GoFa12WithSchunkEGU60AndTorqueControl",
]

GOFA_DEFAULT_JOINT_POSITIONS = {
    "joint_1": 0.0,
    "joint_2": -0.7853981633974483,
    "joint_3": 1.0471975511965976,
    "joint_4": 0.0,
    "joint_5": 0.7853981633974483,
    "joint_6": 1.5707963267948966,
}
GOFA_ARM_JOINTS = tuple(GOFA_DEFAULT_JOINT_POSITIONS.keys())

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
            *GOFA_ARM_JOINTS,
            tool_joint_name,
        ),
        plx_cfg=OpenPLXArticulationCfg(
            bundle_name="gofa",
            model_name=model_name,
            model_path=Path(__file__).parent / Path(f"models/gofa_{gofa_variant}_variants.openplx"),
            signal_interface_name="signal_interface",
            read_mode=Physics3DReadMode(),
            additional_bundle_paths=GOFA_BUNDLE_DEPENDENCY_PATHS,
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos={
                **GOFA_DEFAULT_JOINT_POSITIONS,
                tool_joint_name: tool_default_position,
            }
        ),
        controllers={
            "joint_1": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
            "joint_2": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
            "joint_3": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
            "joint_4": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
            "joint_5": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
            "joint_6": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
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


GOFA_5_SCHUNK_EGPC_FINGER2_CFG = make_gofa_with_gripper_cfg(
    model_name="GoFa5WithSchunkEGPCFinger2AndPositionControl",
    gofa_variant=5,
    tool_joint_name="tool.left_finger_joint",
    end_body="tool.gripper_module",
    ee_frame_name="tool.gripper_module.ee_frame",
    tool_default_position=0.006,
)
"""Configuration for the ABB GoFa CRB 15000-5 with the Schunk EGP-C 'Finger 2' model.
This model has straight fingers, with a thin gap between them at closed position."""

GOFA_12_SCHUNK_EGU_60_CFG = make_gofa_with_gripper_cfg(
    model_name="GoFa12WithSchunkEGU60AndPositionControl",
    gofa_variant=12,
    tool_joint_name="tool.finger_joint_1",
    end_body="tool.gripper_house",
    ee_frame_name="tool.gripper_house.ee_frame",
    tool_default_position=0.06,
)
"""Configuration for the ABB GoFa CRB 15000-12 with the Schunk EGU 60 gripper."""

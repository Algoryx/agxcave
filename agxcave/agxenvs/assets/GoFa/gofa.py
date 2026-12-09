from pathlib import Path
from typing import Literal, Mapping, Sequence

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
    "GoFa12WithWARASchunkEGU60AndPositionControl",
    "GoFa12WithWARASchunkEGU60AndVelocityControl",
    "GoFa12WithWARASchunkEGU60AndTorqueControl",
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
# The WARA gripper is mounted turned 90 deg about the flange: joint_6 at 0 rad (not pi/2) keeps its wrist
# camera on the side facing forward (+x, towards the WARA boxes).
GOFA_WARA_DEFAULT_JOINT_POSITIONS = {
    **GOFA_DEFAULT_JOINT_POSITIONS,
    "joint_2": -0.5345518309,
    "joint_3": 0.8493553902,
    "joint_5": 1.2559927675,
    "joint_6": 0.0,
}

GOFA_BUNDLE_DEPENDENCY_PATHS = (
    Path(__file__).resolve().parents[1] / "grippers/schunk_EGP_C",
    Path(__file__).resolve().parents[1] / "grippers/schunk_EGU_60",
)

_GOFA_5_joint_velocity_limits = (
    2.18,
    2.18,
    2.44,
    3.49,
    3.49,
    3.49,
)

_GOFA_12_joint_velocity_limits = (
    2.09,
    2.09,
    2.18,
    3.49,
    3.49,
    3.49,
)


# Arm joints' controller damping (N m s/rad). With the stiffness 1e6 the time constant (damping /
# stiffness) is 0.026 s: the arm follows its position targets within a few steps. Fitted to recordings of
# the real GoFa (joint angles replayed as targets). The previous 8e5 (0.8 s) made the arm lag the real one
# by up to about 1 s in fast motions; on held-out recordings 2.6e4 lowers the joint angle RMS error in two
# of three (0.051 -> 0.033 and 0.048 -> 0.032 rad) and raises it in one (0.083 -> 0.106 rad).
GOFA_ARM_DAMPING = 2.6e4


def make_gofa_with_gripper_cfg(
    model_name: GoFaWithGripperControlModels,
    gofa_variant: int,
    tool_joint_name: str,
    end_body: str,
    ee_frame_name: str,
    tool_default_position: float,
    joint_velocity_limits: Sequence[float | None] = (None,) * 6,
    tool_velocity_limit: float | None = None,
    arm_default_positions: Mapping[str, float] = GOFA_DEFAULT_JOINT_POSITIONS,
) -> ArticulationCfg:
    return ArticulationCfg(
        reference_body_name="base_link",
        ee_frame_name=ee_frame_name,
        joint_names=(
            *GOFA_ARM_JOINTS,
            tool_joint_name,
        ),
        plx_cfg=OpenPLXArticulationCfg(
            namespace="gofa",
            model_name=model_name,
            model_path=Path(__file__).parent / Path(f"models/gofa_{gofa_variant}_variants.openplx"),
            signal_interface_name="signal_interface",
            read_mode=Physics3DReadMode(),
            additional_bundle_paths=GOFA_BUNDLE_DEPENDENCY_PATHS,
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos={
                **arm_default_positions,
                tool_joint_name: tool_default_position,
            }
        ),
        controllers={
            "joint_1": ImplicitJointControllerCfg(
                stiffness=1e6,
                damping=GOFA_ARM_DAMPING,
                velocity_limits=(
                    -joint_velocity_limits[0] if joint_velocity_limits[0] is not None else None,
                    joint_velocity_limits[0],
                ),
            ),
            "joint_2": ImplicitJointControllerCfg(
                stiffness=1e6,
                damping=GOFA_ARM_DAMPING,
                velocity_limits=(
                    -joint_velocity_limits[1] if joint_velocity_limits[1] is not None else None,
                    joint_velocity_limits[1],
                ),
            ),
            "joint_3": ImplicitJointControllerCfg(
                stiffness=1e6,
                damping=GOFA_ARM_DAMPING,
                velocity_limits=(
                    -joint_velocity_limits[2] if joint_velocity_limits[2] is not None else None,
                    joint_velocity_limits[2],
                ),
            ),
            "joint_4": ImplicitJointControllerCfg(
                stiffness=1e6,
                damping=GOFA_ARM_DAMPING,
                velocity_limits=(
                    -joint_velocity_limits[3] if joint_velocity_limits[3] is not None else None,
                    joint_velocity_limits[3],
                ),
            ),
            "joint_5": ImplicitJointControllerCfg(
                stiffness=1e6,
                damping=GOFA_ARM_DAMPING,
                velocity_limits=(
                    -joint_velocity_limits[4] if joint_velocity_limits[4] is not None else None,
                    joint_velocity_limits[4],
                ),
            ),
            "joint_6": ImplicitJointControllerCfg(
                stiffness=1e6,
                damping=GOFA_ARM_DAMPING,
                velocity_limits=(
                    -joint_velocity_limits[5] if joint_velocity_limits[5] is not None else None,
                    joint_velocity_limits[5],
                ),
            ),
            tool_joint_name: ImplicitJointControllerCfg(
                stiffness=1e7,
                damping=5e5,
                velocity_limits=(
                    -tool_velocity_limit if tool_velocity_limit is not None else None,
                    tool_velocity_limit,
                ),
            ),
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
    joint_velocity_limits=_GOFA_5_joint_velocity_limits,
    tool_velocity_limit=0.03,  # From data sheet on Co-act EGP-C (6 mm / 0.2 s)
)
"""Configuration for the ABB GoFa CRB 15000-5 with the Schunk EGP-C 'Finger 2' model.

This model has straight fingers, with a thin gap between them at closed position.
This configuration uses position commands for the joints.
"""

GOFA_5_SCHUNK_EGPC_FINGER2_VEL_CTRL_CFG = make_gofa_with_gripper_cfg(
    model_name="GoFa5WithSchunkEGPCFinger2AndVelocityControl",
    gofa_variant=5,
    tool_joint_name="tool.left_finger_joint",
    end_body="tool.gripper_module",
    ee_frame_name="tool.gripper_module.ee_frame",
    tool_default_position=0.006,
    joint_velocity_limits=_GOFA_5_joint_velocity_limits,
    tool_velocity_limit=0.03,  # From data sheet on Co-act EGP-C (6 mm / 0.2 s)
)
"""Configuration for the ABB GoFa CRB 15000-5 with the Schunk EGP-C 'Finger 2' model.

This model has straight fingers, with a thin gap between them at closed position.
This configuration uses velocity commands for the joints.
"""

GOFA_12_SCHUNK_EGU_60_CFG = make_gofa_with_gripper_cfg(
    model_name="GoFa12WithSchunkEGU60AndPositionControl",
    gofa_variant=12,
    tool_joint_name="tool.finger_joint_1",
    end_body="tool.gripper_house",
    ee_frame_name="tool.gripper_house.ee_frame",
    tool_default_position=0.06,
    joint_velocity_limits=_GOFA_12_joint_velocity_limits,
    tool_velocity_limit=0.110,  # From data sheet provided by Schunk
)
"""Configuration for the ABB GoFa CRB 15000-12 with the Schunk EGU 60 gripper.

This configuration uses position commands for the joints.
"""

GOFA_12_WARA_SCHUNK_EGU_60_CFG = make_gofa_with_gripper_cfg(
    model_name="GoFa12WithWARASchunkEGU60AndPositionControl",
    gofa_variant=12,
    tool_joint_name="tool.finger_joint_1",
    end_body="tool.gripper_house",
    ee_frame_name="tool.gripper_house.ee_frame",
    tool_default_position=0.06,
    joint_velocity_limits=_GOFA_12_joint_velocity_limits,
    tool_velocity_limit=0.110,
    arm_default_positions=GOFA_WARA_DEFAULT_JOINT_POSITIONS,
)
"""ABB GoFa CRB 15000-12 with position control and the WARA-specific Schunk EGU 60 fingers."""

GOFA_12_WARA_SCHUNK_EGU_60_VEL_CTRL_CFG = make_gofa_with_gripper_cfg(
    model_name="GoFa12WithWARASchunkEGU60AndVelocityControl",
    gofa_variant=12,
    tool_joint_name="tool.finger_joint_1",
    end_body="tool.gripper_house",
    ee_frame_name="tool.gripper_house.ee_frame",
    tool_default_position=0.06,
    joint_velocity_limits=_GOFA_12_joint_velocity_limits,
    tool_velocity_limit=0.110,
    arm_default_positions=GOFA_WARA_DEFAULT_JOINT_POSITIONS,
)
"""ABB GoFa CRB 15000-12 with velocity control and the WARA-specific Schunk EGU 60 fingers."""

GOFA_12_WARA_SCHUNK_EGU_60_TORQUE_CTRL_CFG = make_gofa_with_gripper_cfg(
    model_name="GoFa12WithWARASchunkEGU60AndTorqueControl",
    gofa_variant=12,
    tool_joint_name="tool.finger_joint_1",
    end_body="tool.gripper_house",
    ee_frame_name="tool.gripper_house.ee_frame",
    tool_default_position=0.06,
    joint_velocity_limits=_GOFA_12_joint_velocity_limits,
    tool_velocity_limit=0.110,
    arm_default_positions=GOFA_WARA_DEFAULT_JOINT_POSITIONS,
)
"""ABB GoFa CRB 15000-12 with torque control and the WARA-specific Schunk EGU 60 fingers."""

from pathlib import Path
from typing import Literal

from agxcave.agxenvs.assets import ArticulationCfg
from agxcave.agxenvs.assets.openplx_load_cfg import OpenPLXArticulationCfg, Physics3DReadMode
from agxcave.agxenvs.control.controllers import IdealPDJointControllerCfg, JointControllerBaseCfg

UnitreeH1ControlModels = Literal[
    "UnitreeH1ToolTorqueControl",
    "UnitreeH1ToolPositionControl",
    "UnitreeH1ToolVelocityControl",
]


UNITREE_H1_JOINT_POSITIONS: dict[str, float] = {
    "left_hip_yaw_joint": 0.0,
    "left_hip_roll_joint": 0.0,
    "left_hip_pitch_joint": -0.1,
    "left_knee_joint": 0.3,
    "left_ankle_joint": -0.2,
    "right_hip_yaw_joint": 0.0,
    "right_hip_roll_joint": 0.0,
    "right_hip_pitch_joint": -0.1,
    "right_knee_joint": 0.3,
    "right_ankle_joint": -0.2,
    "torso_joint": 0.0,
    "left_shoulder_pitch_joint": 0.0,
    "left_shoulder_roll_joint": 0.0,
    "left_shoulder_yaw_joint": 0.0,
    "left_elbow_joint": 1.2,
    "right_shoulder_pitch_joint": 0.0,
    "right_shoulder_roll_joint": 0.0,
    "right_shoulder_yaw_joint": 0.0,
    "right_elbow_joint": 1.2,
}

UNITREE_H1_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_yaw_joint",
    "left_hip_roll_joint",
    "left_hip_pitch_joint",
    "left_knee_joint",
    "left_ankle_joint",
    "right_hip_yaw_joint",
    "right_hip_roll_joint",
    "right_hip_pitch_joint",
    "right_knee_joint",
    "right_ankle_joint",
    "torso_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
)

UNITREE_H1_BODY_NAMES: tuple[str, ...] = (
    "pelvis",
    "torso_link",
    "left_hip_yaw_link",
    "left_hip_roll_link",
    "left_hip_pitch_link",
    "left_knee_link",
    "left_ankle_link",
    "right_hip_yaw_link",
    "right_hip_roll_link",
    "right_hip_pitch_link",
    "right_knee_link",
    "right_ankle_link",
    "left_shoulder_pitch_link",
    "left_shoulder_roll_link",
    "left_shoulder_yaw_link",
    "left_elbow_link",
    "right_shoulder_pitch_link",
    "right_shoulder_roll_link",
    "right_shoulder_yaw_link",
    "right_elbow_link",
)

UNITREE_H1_FOOT_BODY_NAMES: tuple[str, str] = (
    "left_ankle_link",
    "right_ankle_link",
)

UNITREE_H1_CONTROLLERS: dict[str, JointControllerBaseCfg] = {
    "left_hip_yaw_joint": IdealPDJointControllerCfg(stiffness=150.0, damping=2.0),
    "left_hip_roll_joint": IdealPDJointControllerCfg(stiffness=150.0, damping=2.0),
    "left_hip_pitch_joint": IdealPDJointControllerCfg(stiffness=150.0, damping=2.0),
    "right_hip_yaw_joint": IdealPDJointControllerCfg(stiffness=150.0, damping=2.0),
    "right_hip_roll_joint": IdealPDJointControllerCfg(stiffness=150.0, damping=2.0),
    "right_hip_pitch_joint": IdealPDJointControllerCfg(stiffness=150.0, damping=2.0),
    "left_knee_joint": IdealPDJointControllerCfg(stiffness=200.0, damping=4.0),
    "right_knee_joint": IdealPDJointControllerCfg(stiffness=200.0, damping=4.0),
    "left_ankle_joint": IdealPDJointControllerCfg(stiffness=40.0, damping=2.0),
    "right_ankle_joint": IdealPDJointControllerCfg(stiffness=40.0, damping=2.0),
    "torso_joint": IdealPDJointControllerCfg(stiffness=300.0, damping=6.0),
    "left_shoulder_pitch_joint": IdealPDJointControllerCfg(stiffness=150.0, damping=2.0),
    "left_shoulder_roll_joint": IdealPDJointControllerCfg(stiffness=150.0, damping=2.0),
    "left_shoulder_yaw_joint": IdealPDJointControllerCfg(stiffness=150.0, damping=2.0),
    "right_shoulder_pitch_joint": IdealPDJointControllerCfg(stiffness=150.0, damping=2.0),
    "right_shoulder_roll_joint": IdealPDJointControllerCfg(stiffness=150.0, damping=2.0),
    "right_shoulder_yaw_joint": IdealPDJointControllerCfg(stiffness=150.0, damping=2.0),
    "left_elbow_joint": IdealPDJointControllerCfg(stiffness=100.0, damping=2.0),
    "right_elbow_joint": IdealPDJointControllerCfg(stiffness=100.0, damping=2.0),
}


def make_unitree_h1_cfg(model_name: UnitreeH1ControlModels) -> ArticulationCfg:
    return ArticulationCfg(
        reference_body_name="pelvis",
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 1.0742),
            joint_pos=UNITREE_H1_JOINT_POSITIONS,
        ),
        plx_cfg=OpenPLXArticulationCfg(
            namespace="UnitreeH1",
            model_name=model_name,
            model_path=Path(__file__).parent / "openPLX/unitree_h1.openplx",
            signal_interface_name="rl_interface",
            read_mode=Physics3DReadMode(),
        ),
        joint_names=UNITREE_H1_JOINT_NAMES,
        controllers=UNITREE_H1_CONTROLLERS,
    )


UNITREE_H1_CFG = make_unitree_h1_cfg("UnitreeH1ToolTorqueControl")

UNITREE_H1_DEFORMABLE_CFG = UNITREE_H1_CFG.replace(
    plx_cfg=UNITREE_H1_CFG.plx_cfg.replace(
        model_name="UnitreeH1ToolTorqueControlWithDeformers",
        model_path=UNITREE_H1_CFG.plx_cfg.model_path.with_name("unitree_h1_deformable.openplx"),
    ),
)

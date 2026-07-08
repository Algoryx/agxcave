from pathlib import Path
from typing import Literal

from agxcave.agxenvs.assets import ArticulationCfg
from agxcave.agxenvs.assets.openplx_cfg import OpenplxCfg, Physics3DReadMode
from agxcave.agxenvs.control.controllers import IdealPDJointControllerCfg


UnitreeH1ControlModels = Literal[
    "SceneUnitreeH1ToolTorqueControl",
    "SceneUnitreeH1ToolPositionControl",
    "SceneUnitreeH1ToolVelocityControl",
]


UNITREE_H1_JOINT_POSITIONS: dict[str, float] = {
    "unitreeH1.left_hip_yaw_joint": 0.0,
    "unitreeH1.left_hip_roll_joint": 0.0,
    "unitreeH1.left_hip_pitch_joint": -0.1,
    "unitreeH1.left_knee_joint": 0.3,
    "unitreeH1.left_ankle_joint": -0.2,
    "unitreeH1.right_hip_yaw_joint": 0.0,
    "unitreeH1.right_hip_roll_joint": 0.0,
    "unitreeH1.right_hip_pitch_joint": -0.1,
    "unitreeH1.right_knee_joint": 0.3,
    "unitreeH1.right_ankle_joint": -0.2,
    "unitreeH1.torso_joint": 0.0,
    "unitreeH1.left_shoulder_pitch_joint": 0.0,
    "unitreeH1.left_shoulder_roll_joint": 0.0,
    "unitreeH1.left_shoulder_yaw_joint": 0.0,
    "unitreeH1.left_elbow_joint": 1.2,
    "unitreeH1.right_shoulder_pitch_joint": 0.0,
    "unitreeH1.right_shoulder_roll_joint": 0.0,
    "unitreeH1.right_shoulder_yaw_joint": 0.0,
    "unitreeH1.right_elbow_joint": 1.2,
}

UNITREE_H1_JOINT_NAMES: tuple[str, ...] = (
    "unitreeH1.left_hip_yaw_joint",
    "unitreeH1.left_hip_roll_joint",
    "unitreeH1.left_hip_pitch_joint",
    "unitreeH1.left_knee_joint",
    "unitreeH1.left_ankle_joint",
    "unitreeH1.right_hip_yaw_joint",
    "unitreeH1.right_hip_roll_joint",
    "unitreeH1.right_hip_pitch_joint",
    "unitreeH1.right_knee_joint",
    "unitreeH1.right_ankle_joint",
    "unitreeH1.torso_joint",
    "unitreeH1.left_shoulder_pitch_joint",
    "unitreeH1.left_shoulder_roll_joint",
    "unitreeH1.left_shoulder_yaw_joint",
    "unitreeH1.left_elbow_joint",
    "unitreeH1.right_shoulder_pitch_joint",
    "unitreeH1.right_shoulder_roll_joint",
    "unitreeH1.right_shoulder_yaw_joint",
    "unitreeH1.right_elbow_joint",
)

UNITREE_H1_CONTROLLERS = {
    "unitreeH1.left_hip_yaw_joint": IdealPDJointControllerCfg(stiffness=150.0, damping=2.0),
    "unitreeH1.left_hip_roll_joint": IdealPDJointControllerCfg(stiffness=150.0, damping=2.0),
    "unitreeH1.left_hip_pitch_joint": IdealPDJointControllerCfg(stiffness=150.0, damping=2.0),
    "unitreeH1.right_hip_yaw_joint": IdealPDJointControllerCfg(stiffness=150.0, damping=2.0),
    "unitreeH1.right_hip_roll_joint": IdealPDJointControllerCfg(stiffness=150.0, damping=2.0),
    "unitreeH1.right_hip_pitch_joint": IdealPDJointControllerCfg(stiffness=150.0, damping=2.0),
    "unitreeH1.left_knee_joint": IdealPDJointControllerCfg(stiffness=200.0, damping=4.0),
    "unitreeH1.right_knee_joint": IdealPDJointControllerCfg(stiffness=200.0, damping=4.0),
    "unitreeH1.left_ankle_joint": IdealPDJointControllerCfg(stiffness=40.0, damping=2.0),
    "unitreeH1.right_ankle_joint": IdealPDJointControllerCfg(stiffness=40.0, damping=2.0),
    "unitreeH1.torso_joint": IdealPDJointControllerCfg(stiffness=300.0, damping=6.0),
    "unitreeH1.left_shoulder_pitch_joint": IdealPDJointControllerCfg(stiffness=150.0, damping=2.0),
    "unitreeH1.left_shoulder_roll_joint": IdealPDJointControllerCfg(stiffness=150.0, damping=2.0),
    "unitreeH1.left_shoulder_yaw_joint": IdealPDJointControllerCfg(stiffness=150.0, damping=2.0),
    "unitreeH1.right_shoulder_pitch_joint": IdealPDJointControllerCfg(stiffness=150.0, damping=2.0),
    "unitreeH1.right_shoulder_roll_joint": IdealPDJointControllerCfg(stiffness=150.0, damping=2.0),
    "unitreeH1.right_shoulder_yaw_joint": IdealPDJointControllerCfg(stiffness=150.0, damping=2.0),
    "unitreeH1.left_elbow_joint": IdealPDJointControllerCfg(stiffness=100.0, damping=2.0),
    "unitreeH1.right_elbow_joint": IdealPDJointControllerCfg(stiffness=100.0, damping=2.0),
}


def make_unitree_h1_cfg(model_name: UnitreeH1ControlModels) -> ArticulationCfg:
    return ArticulationCfg(
        model_name=model_name,
        reference_body_name="unitreeH1.pelvis",
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 1.0742),
            joint_pos=UNITREE_H1_JOINT_POSITIONS,
        ),
        plx_cfg=OpenplxCfg(
            bundle_name="",
            model_path=Path(__file__).parent / "openPLX/unitree_h1.openplx",
            signal_interface_name="rl_interface",
            read_mode=Physics3DReadMode(),
        ),
        joint_names=UNITREE_H1_JOINT_NAMES,
        controllers=UNITREE_H1_CONTROLLERS,
    )


UNITREE_H1_CFG = make_unitree_h1_cfg("SceneUnitreeH1ToolTorqueControl")

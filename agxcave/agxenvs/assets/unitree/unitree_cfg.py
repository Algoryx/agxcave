from pathlib import Path
from typing import ClassVar, Literal
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.assets import ArticulationCfg
from agxcave.agxenvs.assets.unitree.unitree import UnitreeH1
from agxcave.agxenvs.control.controllers import IdealPDJointControllerCfg
from agxcave.agxenvs.assets.openplx_cfg import OpenplxCfg, Physics3DReadMode


# The 3 scenes from humanoid.openplx
HumanoidControlModels = Literal[
    "SceneUnitreeH1ToolTorqueControl",
    "SceneUnitreeH1ToolPositionControl",
    "SceneUnitreeH1ToolVelocityControl"
]

@configclass
class UnitreeH1Cfg(ArticulationCfg):
    class_type: ClassVar[type[UnitreeH1]] = UnitreeH1

    model_name: HumanoidControlModels = "SceneUnitreeH1ToolTorqueControl"
    reference_body_name: str = "unitreeH1.pelvis"

    # AGXCave's flat terrain sits at z=0, so we spawn the robot above it explicitly.
    init_state = ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 1.0742))

    visual_body_color: tuple[float, float, float] | None = (0.45, 0.02, 0.015)
    visual_logo_color: tuple[float, float, float] | None = (1.0, 1.0, 1.0)

    plx_cfg = OpenplxCfg(
        bundle_name="",
        model_path=Path(__file__).parent / "openPLX/unitree_h1.openplx",
        signal_interface_name="rl_interface",
        read_mode=Physics3DReadMode(),
    )

    joint_names: ClassVar[tuple[str, ...]] = (
        'unitreeH1.left_hip_yaw_joint', 'unitreeH1.left_hip_roll_joint', 'unitreeH1.left_hip_pitch_joint',
        'unitreeH1.left_knee_joint', 'unitreeH1.left_ankle_joint', 'unitreeH1.right_hip_yaw_joint',
        'unitreeH1.right_hip_roll_joint', 'unitreeH1.right_hip_pitch_joint', 'unitreeH1.right_knee_joint',
        'unitreeH1.right_ankle_joint', 'unitreeH1.torso_joint', 'unitreeH1.left_shoulder_pitch_joint',
        'unitreeH1.left_shoulder_roll_joint', 'unitreeH1.left_shoulder_yaw_joint', 'unitreeH1.left_elbow_joint',
        'unitreeH1.right_shoulder_pitch_joint', 'unitreeH1.right_shoulder_roll_joint', 'unitreeH1.right_shoulder_yaw_joint',
        'unitreeH1.right_elbow_joint'
    )

    joint_positions: ClassVar[dict[str, float]] = {
        'unitreeH1.left_hip_yaw_joint': 0.0,
        'unitreeH1.left_hip_roll_joint': 0.0,
        'unitreeH1.left_hip_pitch_joint': -0.1,
        'unitreeH1.left_knee_joint': 0.3,
        'unitreeH1.left_ankle_joint': -0.2,
        'unitreeH1.right_hip_yaw_joint': 0.0,
        'unitreeH1.right_hip_roll_joint': 0.0,
        'unitreeH1.right_hip_pitch_joint': -0.1,
        'unitreeH1.right_knee_joint': 0.3,
        'unitreeH1.right_ankle_joint': -0.2,
        'unitreeH1.torso_joint': 0.0,
        'unitreeH1.left_shoulder_pitch_joint': 0.0,
        'unitreeH1.left_shoulder_roll_joint': 0.0,
        'unitreeH1.left_shoulder_yaw_joint': 0.0,
        'unitreeH1.left_elbow_joint': 1.2,
        'unitreeH1.right_shoulder_pitch_joint': 0.0,
        'unitreeH1.right_shoulder_roll_joint': 0.0,
        'unitreeH1.right_shoulder_yaw_joint': 0.0,
        'unitreeH1.right_elbow_joint': 1.2,
    }
    
    controllers = {
        # --- HIPS (Kp: 150, Kd: 2) ---
        "unitreeH1.left_hip_yaw_joint": IdealPDJointControllerCfg(stiffness=150.0, damping=2.0),
        "unitreeH1.left_hip_roll_joint": IdealPDJointControllerCfg(stiffness=150.0, damping=2.0),
        "unitreeH1.left_hip_pitch_joint": IdealPDJointControllerCfg(stiffness=150.0, damping=2.0),
        "unitreeH1.right_hip_yaw_joint": IdealPDJointControllerCfg(stiffness=150.0, damping=2.0),
        "unitreeH1.right_hip_roll_joint": IdealPDJointControllerCfg(stiffness=150.0, damping=2.0),
        "unitreeH1.right_hip_pitch_joint": IdealPDJointControllerCfg(stiffness=150.0, damping=2.0),

        # --- KNEES (Kp: 200, Kd: 4) ---
        "unitreeH1.left_knee_joint": IdealPDJointControllerCfg(stiffness=200.0, damping=4.0),
        "unitreeH1.right_knee_joint": IdealPDJointControllerCfg(stiffness=200.0, damping=4.0),

        # --- ANKLES (Kp: 40, Kd: 2) ---
        "unitreeH1.left_ankle_joint": IdealPDJointControllerCfg(stiffness=40.0, damping=2.0),
        "unitreeH1.right_ankle_joint": IdealPDJointControllerCfg(stiffness=40.0, damping=2.0),

        # --- TORSO (Kp: 300, Kd: 6) ---
        "unitreeH1.torso_joint": IdealPDJointControllerCfg(stiffness=300.0, damping=6.0),

        # --- SHOULDERS (Kp: 150, Kd: 2) ---
        "unitreeH1.left_shoulder_pitch_joint": IdealPDJointControllerCfg(stiffness=150.0, damping=2.0),
        "unitreeH1.left_shoulder_roll_joint": IdealPDJointControllerCfg(stiffness=150.0, damping=2.0),
        "unitreeH1.left_shoulder_yaw_joint": IdealPDJointControllerCfg(stiffness=150.0, damping=2.0),
        "unitreeH1.right_shoulder_pitch_joint": IdealPDJointControllerCfg(stiffness=150.0, damping=2.0),
        "unitreeH1.right_shoulder_roll_joint": IdealPDJointControllerCfg(stiffness=150.0, damping=2.0),
        "unitreeH1.right_shoulder_yaw_joint": IdealPDJointControllerCfg(stiffness=150.0, damping=2.0),

        # --- ELBOWS (Kp: 100, Kd: 2) ---
        "unitreeH1.left_elbow_joint": IdealPDJointControllerCfg(stiffness=100.0, damping=2.0),
        "unitreeH1.right_elbow_joint": IdealPDJointControllerCfg(stiffness=100.0, damping=2.0),
    }

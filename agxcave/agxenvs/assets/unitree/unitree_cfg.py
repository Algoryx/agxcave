from pathlib import Path
from typing import ClassVar, Literal
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.assets import ArticulationCfg
from agxcave.agxenvs.assets.unitree.unitree import UnitreeH1
from agxcave.agxenvs.control.controllers import IdealPDJointControllerCfg
from agxcave.agxenvs.assets.openplx_cfg import OpenplxCfg


# Matching Omar's 3 exact scenes from humanoid.openplx
HumanoidControlModels = Literal[
    "SceneUnitreeH1ToolTorqueControl",
    "SceneUnitreeH1ToolPositionControl",
    "SceneUnitreeH1ToolVelocityControl"
]

@configclass
class UnitreeH1Cfg(ArticulationCfg):
    class_type: ClassVar[type[UnitreeH1]] = UnitreeH1

    plx_model_name: HumanoidControlModels = "SceneUnitreeH1ToolTorqueControl"

    # Omar's setup effectively placed the ground about 1.07 m below the pelvis.
    # AGXCave's flat terrain sits at z=0, so we spawn the robot above it explicitly.
    init_state = ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 1.0742))

    # TODO: After merging !102, import with:
    # from agxcave.agxenvs.assets.openplx_cfg import OpenplxCfg, Physics3DReadMode
    # Then add read_mode=Physics3DReadMode() here and remove the temporary actuator
    # suffix fallback in joint_builder.py.
    plx_cfg = OpenplxCfg(
        bundle_name="", # Or try None if "" doesn't work
        model_path=Path(__file__).parent / "openPLX/unitree_h1.openplx",
        signal_interface_name="rl_interface" 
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
    
    
    
    
    
    # Use these if I plan to implement the other control modes. For now, the plx_cfg is doing the heavy lifting of setting up the signal interface and model path for me, so I don't need to mess with these.
    
    # def set_model(self, model_name: HumanoidControlModels) -> None:
    #     self.plx_model_name = model_name
    #     # Using the native agxcave plx_cfg object!
    #     self.plx_cfg.model_path = Path(__file__).parent / "openPLX/unitree_h1.openplx"
    #     self.plx_cfg.signal_interface_name = "rl_interface"

    # def __post_init__(self) -> None:
    #     self.set_model(self.plx_model_name)

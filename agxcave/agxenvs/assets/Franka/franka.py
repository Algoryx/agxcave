from pathlib import Path
from typing import Literal

from agxcave.agxenvs.assets import ArticulationCfg, KinematicChainCfg
from agxcave.agxenvs.assets.openplx_load_cfg import OpenPLXArticulationCfg, Physics3DReadMode
from agxcave.agxenvs.control.controllers import ImplicitJointControllerCfg, MimicJointControllerCfg

PandaControlModels = Literal[
    "PlxPandaWithToolTorqueControl",
    "PlxPandaWithToolPositionControl",
    "PlxPandaWithToolVelocityControl",
]


def make_franka_cfg(model_name: PandaControlModels) -> ArticulationCfg:
    return ArticulationCfg(
        ee_frame_name="panda_hand.ee_frame",
        reference_body_name="panda_link0",
        joint_names=(
            "panda_joint1",
            "panda_joint2",
            "panda_joint3",
            "panda_joint4",
            "panda_joint5",
            "panda_joint6",
            "panda_joint7",
            "panda_finger_joint1",
            "panda_finger_joint2",
        ),
        plx_cfg=OpenPLXArticulationCfg(
            namespace="Panda.Variants",
            model_name=model_name,
            model_path=Path(__file__).parent / Path("Panda/Variants/PandaWithTool.openplx"),
            signal_interface_name="signal_interface",
            read_mode=Physics3DReadMode(),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos={
                "panda_joint1": 0.0,
                "panda_joint2": -0.569,
                "panda_joint3": 0.0,
                "panda_joint4": -2.810,
                "panda_joint5": 0.0,
                "panda_joint6": 3.037,
                "panda_joint7": 0.741,
                "panda_finger_joint1": 0.04,
                "panda_finger_joint2": 0.04,
            }
        ),
        controllers={
            "panda_joint1": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
            "panda_joint2": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
            "panda_joint3": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
            "panda_joint4": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
            "panda_joint5": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
            "panda_joint6": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
            "panda_joint7": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
            "panda_finger_joint1": ImplicitJointControllerCfg(stiffness=1e6, damping=1e5),
            "panda_finger_joint2": MimicJointControllerCfg(mimic="panda_finger_joint1"),
        },
        kinematic_chains={
            "arm": KinematicChainCfg(
                base_body="panda_link0",
                end_body="panda_hand",
                ee_frame_name="panda_hand.ee_frame",
            ),
        },
    )


FRANKA_PANDA_CFG = make_franka_cfg("PlxPandaWithToolPositionControl")

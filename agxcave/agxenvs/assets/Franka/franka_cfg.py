from pathlib import Path
from typing import ClassVar, Literal

from agxcave.agxenvs.assets import ArticulationCfg
from agxcave.agxenvs.assets import KinematicChainCfg
from agxcave.agxenvs.assets.Franka import FrankaPanda
from agxcave.agxenvs.assets.openplx_cfg import OpenplxCfg, Physics3DReadMode
from agxcave.agxenvs.control.controllers import (
    ImplicitJointControllerCfg,
    MimicJointControllerCfg,
)
from agxcave.agxenvs.utils.configclass import configclass


PandaControlModels = Literal[
    "PlxPandaWithToolTorqueControl",
    "PlxPandaWithToolPositionControl",
    "PlxPandaWithToolVelocityControl",
]


@configclass
class FrankaPandaCfg(ArticulationCfg):
    class_type: ClassVar[type[FrankaPanda]] = FrankaPanda

    # Related to the OpenPLX model.
    model_name: PandaControlModels = "PlxPandaWithToolPositionControl"
    ee_frame_name: str = "panda_hand.ee_frame"
    
    reference_body_name: str = "panda_link0"

    joint_names: tuple[str, ...] = (
        "panda_joint1",
        "panda_joint2",
        "panda_joint3",
        "panda_joint4",
        "panda_joint5",
        "panda_joint6",
        "panda_joint7",
        "panda_finger_joint1",
        "panda_finger_joint2",
    )

    # Connects OpenPLX model to agx
    plx_cfg: OpenplxCfg = OpenplxCfg(
        bundle_name="Panda",
        model_path=Path(__file__).parent / Path("Panda/Variants/PandaWithTool.openplx"),
        signal_interface_name="signal_interface",
        read_mode=Physics3DReadMode(),
    )

    init_state: ArticulationCfg.InitialStateCfg = ArticulationCfg.InitialStateCfg(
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
    )

    controllers: dict = {
        "panda_joint1": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
        "panda_joint2": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
        "panda_joint3": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
        "panda_joint4": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
        "panda_joint5": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
        "panda_joint6": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
        "panda_joint7": ImplicitJointControllerCfg(stiffness=1e6, damping=8e5),
        "panda_finger_joint1": ImplicitJointControllerCfg(stiffness=1e6, damping=1e5),
        "panda_finger_joint2": MimicJointControllerCfg(mimic="panda_finger_joint1"),
    }

    kinematic_chain = KinematicChainCfg(base_body="panda_link0", end_body="panda_hand")


FRANKA_PANDA_CFG = FrankaPandaCfg()
""" Configuration for the Franka panda with panda hand"""

# Viktor Wiberg | viktor.wiberg@algoryx.com

from pathlib import Path
from typing import Literal, ClassVar

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.assets.asset_cfg import ArticulationCfg
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator import KomatsuExcavator

from agxcave.agxenvs.common import ViewerCfg


SignalInterfaceName = Literal[
    "prismatic_joint_velocity", "hinge_joint_velocity", "prismatic_joint_effort"
]


@configclass
class KomatsuExcavatorCfg(ArticulationCfg):
    class_type: type = KomatsuExcavator

    # Related to the OpenPLX model.
    plx_bundle_name: ClassVar[str] = "excavator"
    plx_model_name: ClassVar[str] = "Excavator"
    plx_model_path: ClassVar[Path] = Path(__file__).parent / "openPLX/excavatorPC138US.openplx"
    plx_signal_interface_name: str = "prismatic_joint_velocity"

    create_visual: bool = True
    disable_gravity: bool = False

    # Removes walls and windows from the cabin for better visibility.
    clean_cabin: bool = False


KOMATSU_EXCAVATOR_CFG = KomatsuExcavatorCfg(
    init_joint_pos={
        f"{KomatsuExcavatorCfg.plx_model_name}.RightBoomPrismatic": 0.15,
        f"{KomatsuExcavatorCfg.plx_model_name}.ArmPrismatic": 0.4,
        f"{KomatsuExcavatorCfg.plx_model_name}.BucketPrismatic": 0.0,
        f"{KomatsuExcavatorCfg.plx_model_name}.RightTiltPrismatic": 0.0,
        f"{KomatsuExcavatorCfg.plx_model_name}.TiltRotHinge": 0.0,
    },
    joint_force_limits={
        f"{KomatsuExcavatorCfg.plx_model_name}.RightBoomPrismatic": (-167000, 301000),
        f"{KomatsuExcavatorCfg.plx_model_name}.ArmPrismatic": (-167000, 301000),
        f"{KomatsuExcavatorCfg.plx_model_name}.BucketPrismatic": (-167000, 301000),
        f"{KomatsuExcavatorCfg.plx_model_name}.RightTiltPrismatic": (-167000, 301000),
        f"{KomatsuExcavatorCfg.plx_model_name}.TiltRotHinge": (-167000, 301000),
    },
)


# Camera configuration for a view from the cabin, like an operator would see it.
VIEWER_CABIN_CFG = ViewerCfg(
    origin_type="asset_body",
    body_name=f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.Body",
    eye=(-0.9, 0.0, 0.6),
    center=(-2.7, 4, -0.7),
    up=(0, 0, 1),
    fov=80,
)


if __name__ == "__main__":
    print(KomatsuExcavatorCfg.plx_model_name)

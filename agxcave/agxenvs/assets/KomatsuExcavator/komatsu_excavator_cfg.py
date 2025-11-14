# Viktor Wiberg | viktor.wiberg@algoryx.com

from pathlib import Path
from typing import Literal, Final, Mapping

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.assets.asset_cfg import ArticulationCfg
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator import KomatsuExcavator

from agxcave.agxenvs.common import ViewerCfg


# TODO use this when next AGX version is released
SignalInterface = Literal[
    "prismatic_joint_velocity_interface",
    "hinge_joint_velocity_interface",
    "prismatic_joint_effort_interface",
]

ExcavatorControlModels = Literal[
    "PrismaticVelocityExcavator",
    "HingeVelocityExcavator",
    "PrismaticEffortExcavator",
]

CONTROL_MAPPING: Final[Mapping[ExcavatorControlModels, SignalInterface]] = {
    "PrismaticVelocityExcavator": "prismatic_joint_velocity_interface",
    "PrismaticEffortExcavator": "prismatic_joint_effort_interface",
    "HingeVelocityExcavator": "hinge_joint_velocity_interface",
}


@configclass
class KomatsuExcavatorCfg(ArticulationCfg):
    class_type: type = KomatsuExcavator

    # Related to the OpenPLX model.
    plx_bundle_name = "excavator"
    plx_model_name: ExcavatorControlModels = "PrismaticVelocityExcavator"
    plx_model_path: Path | None = None
    plx_signal_interface_name: SignalInterface | None = None
    # special case because the tilt uses push-pull pairs and boom hinger go in opposite directions
    plx_signal_signs: dict[str, float] = {
        "bucket_tilt_left_prismatic": 1,
        "bucket_tilt_right_prismatic": -1,
        "boom_left_hinge": 1,
        "boom_right_hinge": -1,
    }

    joint_names = ("boom", "arm", "bucket_curl", "bucket_rot", "bucket_tilt")

    # Removes walls and windows from the cabin for better visibility.
    clean_cabin: bool = False

    def __post_init__(self) -> None:
        if self.plx_signal_interface_name is None:
            self.plx_signal_interface_name = CONTROL_MAPPING[self.plx_model_name]

        if self.plx_model_path is None:
            self.plx_model_path = Path(__file__).parent / f"openPLX/{self.plx_model_name}.openplx"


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

# Viktor Wiberg | viktor.wiberg@algoryx.com

from pathlib import Path
from typing import Literal, ClassVar

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.assets.openplx_cfg import OpenplxCfg
from agxcave.agxenvs.assets import ArticulationCfg
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator import KomatsuExcavator

from agxcave.agxenvs.common import ViewerCfg


ExcavatorControlModels = Literal[
    "PrismaticVelocityExcavator",
    "HingeVelocityExcavator",
    "PrismaticEffortExcavator",
]


@configclass
class KomatsuExcavatorCfg(ArticulationCfg):
    class_type: ClassVar[type[KomatsuExcavator]] = KomatsuExcavator

    # Related to the OpenPLX model.
    plx_model_name: ExcavatorControlModels = "PrismaticVelocityExcavator"
    # Removes walls and windows from the cabin for better visibility.
    clean_cabin: bool = False

    joint_names: tuple[str, ...] = ("boom", "arm", "bucket_curl", "bucket_rot", "bucket_tilt")

    # Connects OpenPLX model to agx
    plx_cfg = OpenplxCfg(
        bundle_name="excavator",
        signal_interface_name="signal_interface",
        joint_to_plx_joints={
            "boom": (
                "boom_right_hinge_joint",
                "boom_left_hinge_joint",
                "boom_right_prismatic_joint",
                "boom_left_prismatic_joint",
            ),
            "arm": (
                "arm_hinge_joint",
                "arm_prismatic_joint",
            ),
            "bucket_curl": (
                "bucket_curl_hinge_joint",
                "bucket_curl_prismatic_joint",
            ),
            "bucket_rot": ("bucket_rot_hinge_joint",),
            "bucket_tilt": (
                "bucket_right_tilt_prismatic_joint",
                "bucket_left_tilt_prismatic_joint",
            ),
        },

        joint_scale={
            "boom_right_hinge_joint": -1.0,
            "bucket_right_tilt_prismatic_joint": -1.0,
            "bucket_curl_hinge_joint": -1.0
        },
        joint_offset={
            "boom_left_hinge_joint": 0.47979002320337905,
            "boom_right_hinge_joint": 0.47979002320337905,
            "arm_hinge_joint": -1.6368110668446803,
            "bucket_curl_hinge_joint": -0.8327670103859011
        },
    )

    def __post_init__(self) -> None:
        if self.plx_cfg.model_path is None:
            self.plx_cfg.model_path = (
                Path(__file__).parent / f"openPLX/{self.plx_model_name}.openplx"
            )


KOMATSU_EXCAVATOR_CFG = KomatsuExcavatorCfg(
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={
            "boom": 0.15,
            "arm": 0.4,
            "bucket_curl": 0.0,
            "bucket_rot": 0.0,
            "bucket_tilt": 0.0,
        },
        prefer="prismatic",
    ),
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

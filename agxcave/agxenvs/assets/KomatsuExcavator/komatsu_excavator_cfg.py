# Viktor Wiberg | viktor.wiberg@algoryx.com

from pathlib import Path
from typing import Literal, ClassVar

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.assets.openplx_cfg import OpenplxCfg
from agxcave.agxenvs.assets.asset_cfg import ArticulationCfg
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
        # This mapping connects our joint names with the actuated joints defined in the
        # openplx model. It is only used during initialization of python Joint Objects.
        joint_to_plx_joints={
            "boom": (
                "boom_right_hinge_joint",
                "boom_left_hinge_joint",
            ),
            "arm": ("arm_hinge_joint",),
            "bucket_curl": ("bucket_curl_hinge_joint",),
            "bucket_rot": ("bucket_rot_hinge_joint",),
            "bucket_tilt": (
                "bucket_right_tilt_prismatic_joint",
                "bucket_left_tilt_prismatic_joint",
            ),
        },
        plx_joint_direction={
            "boom_right_hinge_joint": -1,
            "bucket_right_tilt_prismatic_joint": -1,
        },

        joint_to_agx_constraint_mapping={
            "boom": ("LeftBoomPrismatic", "RightBoomPrismatic", "BoomHingeLeft", "BoomHingeRight"),
            "arm": ("ArmPrismatic", "ArmHinge"),
            "bucket_curl": ("BucketPrismatic", "BucketHinge"),
            "bucket_rot": ("TiltRotHinge",),
            "bucket_tilt": ("LeftTiltPrismatic", "RightTiltPrismatic"),
        },
        agx_constraint_direction={
            "BoomHingeRight": -1,
            "RightTiltPrismatic": -1,
        },
        agx_to_plx_constraint_mapping={
            "RightBoomPrismatic": "right_boom_cyl",
            "LeftBoomPrismatic": "left_boom_cyl",
            "BoomHingeRight": "right_boom_hinge",
            "BoomHingeLeft": "left_boom_hinge",
            "ArmPrismatic": "arm_cyl",
            "ArmHinge": "arm_hinge",
            "BucketPrismatic": "bucket_cyl",
            "BucketHinge": "bucket_hinge",
            "TiltRotHinge": "bucket_rot_hinge",
            "LeftTiltPrismatic": "left_tilt_cyl",
            "RightTiltPrismatic": "right_tilt_cyl",
        },
    )

    def __post_init__(self) -> None:
        if self.plx_cfg.model_path is None:
            self.plx_cfg.model_path = (
                Path(__file__).parent / f"openPLX/{self.plx_model_name}.openplx"
            )


KOMATSU_EXCAVATOR_CFG = KomatsuExcavatorCfg(
    init_joint_pos={
        "boom": 0.15,
        "arm": 0.4,
        "bucket_curl": 0.0,
        "bucket_rot": 0.0,
        "bucket_tilt": 0.0,
    },
    joint_force_limits={
        "boom": (-167000, 301000),
        "arm": (-167000, 301000),
        "bucket_curl": (-167000, 301000),
        "bucket_rot": (-167000, 301000),
        "bucket_tilt": (-167000, 301000),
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

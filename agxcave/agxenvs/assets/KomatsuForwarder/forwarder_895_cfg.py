# Viktor Wiberg | viktor.wiberg@algoryx.com

from pathlib import Path
from typing import ClassVar, Literal

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.assets.openplx_cfg import OpenplxCfg
from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895 import Forwarder895
from agxcave.agxenvs.assets.asset_cfg import ArticulationCfg


# Add when we create other OpenPLX models
ForwarderControlModels = Literal["PrismaticVelocityForwarder"]


@configclass
class KomatsuForwarderCfg(ArticulationCfg):
    class_type: ClassVar[type[Forwarder895]] = Forwarder895

    # Related to the OpenPLX model.
    plx_model_name: ForwarderControlModels = "PrismaticVelocityForwarder"

    joint_names: tuple[str, ...] = (
        "slew",
        "boom",
        "stick",
        "extension",
        "grapple_grip",
        "grapple_rotate",
    )

    plx_cfg = OpenplxCfg(
        bundle_name="forwarder",
        signal_interface_name="signal_interface",
        joint_to_agx_constraint_mapping={
            "slew": ("hinge_crane_base_rotation",),
            "boom": ("prismatic_crane",),
            "stick": ("prismatic_crane_top",),
            "extension": ("prismatic_crane_extend",),
            "grapple_grip": ("hinge_gripper_inner",),
            "grapple_rotate": ("hinge_gripper_rotate",),
        },
        agx_constraint_direction={},
        agx_to_plx_constraint_mapping={
            "hinge_crane_base_rotation": "crane_slew_hinge",
            "prismatic_crane": "crane_cyl",
            "prismatic_crane_top": "crane_top_cyl",
            "prismatic_crane_extend": "crane_extend_cyl",
            "hinge_gripper_inner": "gripper_grip_hinge",
            "hinge_gripper_rotate": "gripper_rotate_hinge",
        },
    )

    def __post_init__(self) -> None:
        if self.plx_cfg.model_path is None:
            self.plx_cfg.model_path = (
                Path(__file__).parent / f"openPLX/{self.plx_model_name}.openplx"
            )


KOMATSU_FORWARDER_CFG = KomatsuForwarderCfg()

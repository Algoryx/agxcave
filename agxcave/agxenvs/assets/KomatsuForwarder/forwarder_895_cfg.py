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
        joint_to_plx_joints={
            "slew": ("slew_hinge_joint",),
            "boom": ("boom_prismatic_joint",),
            "stick": ("stick_prismatic_joint",),
            "extension": ("extension_prismatic_joint",),
            "grapple_grip": ("grapple_grip_hinge_joint",),
            "grapple_rotate": ("grapple_rotate_hinge_joint",),
        },
    )

    def __post_init__(self) -> None:
        if self.plx_cfg.model_path is None:
            self.plx_cfg.model_path = (
                Path(__file__).parent / f"openPLX/{self.plx_model_name}.openplx"
            )


KOMATSU_FORWARDER_CFG = KomatsuForwarderCfg()

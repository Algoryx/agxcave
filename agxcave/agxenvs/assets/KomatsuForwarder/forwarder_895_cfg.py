# Viktor Wiberg | viktor.wiberg@algoryx.com

from pathlib import Path
from typing import ClassVar, Literal

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.assets.openplx_cfg import OpenplxCfg
from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895 import Forwarder895
from agxcave.agxenvs.reset_relaxation import RelaxedBodyCfg, RelaxedCfg
from agxcave.agxenvs.assets import ArticulationCfg


# Add when we create other OpenPLX models
ForwarderControlModels = Literal["PrismaticVelocityForwarder"]


@configclass
class KomatsuForwarderCfg(ArticulationCfg):
    class_type: ClassVar[type[Forwarder895]] = Forwarder895

    # Related to the OpenPLX model.
    model_name: ForwarderControlModels = "PrismaticVelocityForwarder"
    reference_body_name: str = "FrontFrame"

    joint_names = (
        "slew_hinge_joint",
        "boom_prismatic_joint",
        "stick_prismatic_joint",
        "extension_prismatic_joint",
        "grapple_grip_hinge_joint",
        "grapple_rotate_hinge_joint",
    )

    plx_cfg = OpenplxCfg(
        bundle_name="forwarder",
        model_path=Path(__file__).parent / Path("openPLX/ForwarderVariants.openplx"),
        signal_interface_name="signal_interface",
    )

    init_state = ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 1.0))

    # Use implicit controllers for all actuated joints by default.
    controllers: dict = {}
    relaxed = RelaxedCfg(
        bodies=(
            RelaxedBodyCfg(body="FrontFrame"),
            RelaxedBodyCfg(body="RearFrame"),
        ),
    )


KOMATSU_FORWARDER_CFG = KomatsuForwarderCfg()

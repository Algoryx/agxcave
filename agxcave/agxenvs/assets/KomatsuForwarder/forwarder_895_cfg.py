# Viktor Wiberg | viktor.wiberg@algoryx.com

from pathlib import Path
from typing import ClassVar, Literal

import agxcave.agxenvs.scene.materials.contact_material_cfg as cm_cfg
from agxcave.agxenvs.assets import ArticulationCfg
from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895 import Forwarder895
from agxcave.agxenvs.assets.openplx_load_cfg import OpenPLXArticulationCfg
from agxcave.agxenvs.utils.configclass import configclass

# Add when we create other OpenPLX models
ForwarderControlModels = Literal["PrismaticVelocityForwarder"]


@configclass
class KomatsuForwarderCfg(ArticulationCfg):
    class_type: ClassVar[type[Forwarder895]] = Forwarder895

    # Related to the OpenPLX model.
    model_name: ForwarderControlModels = "PrismaticVelocityForwarder"
    ee_frame_name: str = "Gripper.ee_frame"
    reference_body_name: str = "FrontFrame"

    joint_names = (
        "slew_hinge_joint",
        "boom_prismatic_joint",
        "stick_prismatic_joint",
        "extension_prismatic_joint",
        "grapple_grip_hinge_joint",
        "grapple_rotate_hinge_joint",
    )

    plx_cfg = OpenPLXArticulationCfg(
        bundle_name="forwarder",
        model_path=Path(__file__).parent / Path("openPLX/ForwarderVariants.openplx"),
        signal_interface_name="signal_interface",
    )

    init_state = ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 1.0))

    # Use implicit controllers for all actuated joints by default.
    controllers: dict = {}


KOMATSU_FORWARDER_CFG = KomatsuForwarderCfg()


FORWARDER_TIRE_TERRAIN_CFG = cm_cfg.ContactMaterialCfg(
    entity1=cm_cfg.AssetMaterialRef(asset_name="robot", material_name="Forwarder895_TireMaterial"),
    entity2=cm_cfg.TerrainMaterialRef(variant="terrain"),
    parameters=cm_cfg.ContactMaterialParametersCfg(
        restitution=0.0,
        friction_coefficient=(
            (1.0, cm_cfg.ParamDirection.PRIMARY_DIRECTION),
            (1.0, cm_cfg.ParamDirection.SECONDARY_DIRECTION),
        ),
    ),
    mode="create",
    friction_model=cm_cfg.FrictionModelCfg(),
)


FORWARDER_GRAPPLE_LOG_CFG = cm_cfg.ContactMaterialCfg(
    entity1=cm_cfg.AssetMaterialRef(asset_name="robot", material_name="ForwarderGripperMaterial"),
    entity2=cm_cfg.AssetMaterialRef(asset_name="log_pile", material_name="LogMaterial"),
    mode="create",
    parameters=cm_cfg.ContactMaterialParametersCfg(
        youngs_modulus=10e9,
        restitution=0.0,
        friction_coefficient=1.0,
    ),
    friction_model=cm_cfg.FrictionModelCfg(),
)

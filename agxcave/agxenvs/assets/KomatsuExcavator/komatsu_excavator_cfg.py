from pathlib import Path
from typing import ClassVar, Literal

import agxcave.agxenvs.scene.materials.contact_material_cfg as cm_cfg
from agxcave.agxenvs.assets import ASSETS_DIR, ArticulationCfg, KinematicChainCfg, PolynomialJointMappingCfg
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator import (
    KomatsuExcavator,
    create_track_friction_model,
)
from agxcave.agxenvs.assets.openplx_load_cfg import OpenPLXArticulationCfg
from agxcave.agxenvs.common import ViewerCfg
from agxcave.agxenvs.control.controllers import (
    DelayedImplicitJointControllerCfg,
    ImplicitJointControllerCfg,
    MimicJointControllerCfg,
)
from agxcave.agxenvs.utils.configclass import configclass

ExcavatorControlModels = Literal[
    "PrismaticVelocityExcavator",
    "HingeVelocityExcavator",
    "PrismaticEffortExcavator",
]


@configclass
class KomatsuExcavatorCfg(ArticulationCfg):
    class_type: ClassVar[type[KomatsuExcavator]] = KomatsuExcavator

    lock_motors_during_relaxation: bool = True

    # Related to the OpenPLX model.
    ee_frame_name: str = "Bucket.G_ObserverBucketEdge"
    reference_body_name: str = "Body"

    joint_names: tuple[str, ...] = (
        "boom_right_hinge_joint",
        "boom_left_hinge_joint",
        "boom_right_prismatic_joint",
        "boom_left_prismatic_joint",
        "arm_hinge_joint",
        "arm_prismatic_joint",
        "bucket_curl_hinge_joint",
        "bucket_curl_prismatic_joint",
        "bucket_rot_hinge_joint",
        "bucket_right_tilt_prismatic_joint",
        "bucket_left_tilt_prismatic_joint",
        "slew_hinge_joint",
    )

    # Connects OpenPLX model to agx
    plx_cfg = OpenPLXArticulationCfg(
        namespace="excavator",
        model_name="PrismaticVelocityExcavator",
        model_path=Path(__file__).parent / Path("openPLX/ExcavatorVariants.openplx"),
        signal_interface_name="signal_interface",
        joint_offset={
            "arm_hinge_joint": -1.636811,
            "boom_left_hinge_joint": 0.479787,
            "boom_right_hinge_joint": 0.479787,
            "bucket_curl_hinge_joint": 0.008209,
        },
    )

    init_state = ArticulationCfg.InitialStateCfg(
        joint_pos={
            "boom_left_hinge_joint": 0.5,
            "boom_right_hinge_joint": 0.5,
            "arm_hinge_joint": -1.5,
            "bucket_curl_hinge_joint": -1.0,
        },
    )

    controllers = {
        "boom_right_prismatic_joint": DelayedImplicitJointControllerCfg(
            delay=14 / 60,  # 0.23 s at 60 Hz; mean of 9–18 steps, rounded up
        ),
        "boom_left_prismatic_joint": MimicJointControllerCfg(
            mimic="boom_right_prismatic_joint",
        ),
        "arm_prismatic_joint": DelayedImplicitJointControllerCfg(
            delay=11 / 60,  # 0.18 s at 60 Hz; mean of 8–13 steps, rounded up
        ),
        "bucket_curl_prismatic_joint": DelayedImplicitJointControllerCfg(
            delay=8 / 60,  # 0.13 s at 60 Hz; mean of 6–9 steps, rounded up
        ),
        "bucket_rot_hinge_joint": DelayedImplicitJointControllerCfg(
            delay=0.0,  # TODO
        ),
        "bucket_right_tilt_prismatic_joint": DelayedImplicitJointControllerCfg(
            delay=0.0,  # TODO
        ),
        "bucket_left_tilt_prismatic_joint": MimicJointControllerCfg(
            mimic="bucket_right_tilt_prismatic_joint",
            control_sign=-1.0,  # NOTE
        ),
        "slew_hinge_joint": DelayedImplicitJointControllerCfg(
            delay=0.0,  # TODO
        ),
    }

    kinematic_chains = {
        "bucket": KinematicChainCfg(
            base_body="UnderCarriage",
            end_body="Bucket",
            ee_frame_name="Bucket.G_ObserverBucketEdge",
        ),
    }

    # Coefficients were fitted from the OpenPLX model using scripts/excavator_model.
    joint_mappings = {
        "boom_right_hinge_joint": PolynomialJointMappingCfg(
            actuator_joint="boom_right_prismatic_joint",
            coefficients=(-0.22304134, 0.48563857, -0.00870497, -0.07801982, 0.01309348),
        ),
        "boom_left_hinge_joint": PolynomialJointMappingCfg(
            actuator_joint="boom_left_prismatic_joint",
            coefficients=(-0.22304134, 0.48563857, -0.00870497, -0.07801982, 0.01309348),
        ),
        "arm_hinge_joint": PolynomialJointMappingCfg(
            actuator_joint="arm_prismatic_joint",
            coefficients=(-0.7056808, 0.23935628, 0.74112597, 0.23927621, 0.02245433),
        ),
        "bucket_curl_hinge_joint": PolynomialJointMappingCfg(
            actuator_joint="bucket_curl_prismatic_joint",
            coefficients=(0.00346087, -0.43516196, 0.05515209, 0.0906984, 0.01771411),
        ),
    }


KOMATSU_EXCAVATOR_CFG = KomatsuExcavatorCfg()
""" Configuration for the real komatsu excavator with hinge commands -> prismatic actuators"""


HINGE_KOMATSU_EXCAVATOR_CFG: KomatsuExcavatorCfg = KOMATSU_EXCAVATOR_CFG.copy()
HINGE_KOMATSU_EXCAVATOR_CFG.plx_cfg.model_name = "HingeVelocityExcavator"
HINGE_KOMATSU_EXCAVATOR_CFG.joint_mappings = {}
HINGE_KOMATSU_EXCAVATOR_CFG.controllers = {
    "boom_right_hinge_joint": ImplicitJointControllerCfg(),
    "boom_left_hinge_joint": MimicJointControllerCfg(mimic="boom_right_hinge_joint"),
    "arm_hinge_joint": ImplicitJointControllerCfg(),
    "bucket_curl_hinge_joint": ImplicitJointControllerCfg(),
    "bucket_rot_hinge_joint": ImplicitJointControllerCfg(),
    "bucket_right_tilt_prismatic_joint": ImplicitJointControllerCfg(),
    "bucket_left_tilt_prismatic_joint": MimicJointControllerCfg(
        mimic="bucket_right_tilt_prismatic_joint",
        control_sign=-1.0,
    ),
    "slew_hinge_joint": ImplicitJointControllerCfg(),
}
""" Simplified configuration with direct hinge commands and no delays"""


def base_observer_name(robot_cfg: KomatsuExcavatorCfg) -> str:
    return robot_cfg.plx_cfg.get_full_name("Body.B1_ObserverBase")


def bucket_edge_frame_name(robot_cfg: KomatsuExcavatorCfg) -> str:
    return robot_cfg.plx_cfg.get_full_name("Bucket.G_ObserverBucketEdge")


def viewer_cabin_cfg(robot_cfg: KomatsuExcavatorCfg) -> ViewerCfg:
    return ViewerCfg(
        origin_type="observer",
        origin_name=base_observer_name(robot_cfg),
        eye=(0.0, 0.7, 0.7),
        center=(3.0, 0.6, 0.3),
        up=(0, 0, 1),
        fov=80,
    )


VIEWER_CABIN_CFG = viewer_cabin_cfg(KOMATSU_EXCAVATOR_CFG)
""" Camera configuration for a view from the cabin, like an operator would see it. """


TRACK_TERRAIN_CFG = cm_cfg.ContactMaterialCfg(
    entity1=cm_cfg.AssetMaterialRef(asset_name="robot", material_name="excavator.ExcavatorTrackMaterial"),
    entity2=cm_cfg.TerrainMaterialRef(variant="terrain"),
    parameters=cm_cfg.ContactMaterialParametersCfg(
        restitution=0.0,
        friction_coefficient=(
            (1.0, cm_cfg.ParamDirection.PRIMARY_DIRECTION),
            (0.25, cm_cfg.ParamDirection.SECONDARY_DIRECTION),
        ),
        friction_compliance=(
            (1e-6, cm_cfg.ParamDirection.PRIMARY_DIRECTION),
            (6.0e-6, cm_cfg.ParamDirection.SECONDARY_DIRECTION),
        ),
    ),
    friction_model=cm_cfg.FrictionModelCfg(
        factory=create_track_friction_model,
        params={
            "asset_name": "robot",
            "ref_body_name": "UnderCarriage",
        },
    ),
)
""" Contact material for track-terrain, which requires a custom friction model """


BUCKET_TERRAIN_CFG = cm_cfg.ContactMaterialCfg(
    entity1=cm_cfg.AssetMaterialRef(asset_name="robot", material_name="ExcavatorBucketMaterial"),
    entity2=cm_cfg.TerrainMaterialRef(variant="terrain"),
    parameters=cm_cfg.ContactMaterialParametersCfg(
        youngs_modulus=1.0e8,
        restitution=0.0,
        friction_coefficient=(0.4, cm_cfg.ParamDirection.BOTH_PRIMARY_AND_SECONDARY),
    ),
)
""" Contact material for bucket-terrain """


BUCKET_PARTICLE_CFG = cm_cfg.ContactMaterialCfg(
    entity1=cm_cfg.AssetMaterialRef(asset_name="robot", material_name="ExcavatorBucketMaterial"),
    entity2=cm_cfg.TerrainMaterialRef(variant="particle"),
    parameters=cm_cfg.ContactMaterialParametersCfg(
        youngs_modulus=1.0e9,
        restitution=0.0,
        friction_coefficient=(0.7, cm_cfg.ParamDirection.BOTH_PRIMARY_AND_SECONDARY),
        rolling_resistance_coefficient=0.7,
    ),
)
""" Contact material for bucket-particles """

EXCAVATOR_CAMERA_FILEPATH = ASSETS_DIR / "KomatsuExcavator/openPLX/Camera.openplx"

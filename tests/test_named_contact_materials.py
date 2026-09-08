import os

import pytest


if "AGX_DIR" not in os.environ:
    pytest.skip(
        "AGX Dynamics environment is not sourced; set AGX_DIR before running named material integration tests.",
        allow_module_level=True,
    )

from agxcave.agxenvs.assets.Franka.franka import FRANKA_PANDA_CFG
from agxcave.agxenvs.assets.GoFa.gofa import GOFA_5_SCHUNK_EGPC_THIN_FINGER_PAD_CFG
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import KOMATSU_EXCAVATOR_CFG
from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895_cfg import KOMATSU_FORWARDER_CFG
from agxcave.agxenvs.assets.asset_cfg import AssetBaseCfg
from agxcave.agxenvs.assets.rigid_body_cfg import BoxRigidBodyCfg
from agxcave.agxenvs.scene import InteractiveScene, InteractiveSceneCfg
from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    AssetMaterialRef,
    ContactMaterialCfg,
    ContactMaterialParametersCfg,
    FrictionModelCfg,
)
from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.sim.simulation_cfg import SimulationCfg
from agxcave.agxenvs.utils.configclass import configclass


@configclass
class _PandaContactSceneCfg(InteractiveSceneCfg):
    robot: AssetBaseCfg = FRANKA_PANDA_CFG
    table: BoxRigidBodyCfg = BoxRigidBodyCfg(
        name="table",
        size=(0.91, 1.28, 1.0),
        material_name="TableMaterial",
        motion_control="static",
        init_state=BoxRigidBodyCfg.InitialStateCfg(
            pos=(0.3439, 0.0, -0.503),
            rot=(0.0, 0.0, 0.70710678, 0.70710678),
        ),
    )
    cube: BoxRigidBodyCfg = BoxRigidBodyCfg(
        name="cube",
        size=(0.048, 0.048, 0.048),
        material_name="BoxMaterial",
        init_state=BoxRigidBodyCfg.InitialStateCfg(pos=(0.5, 0.0, 0.055)),
    )
    cube_table_cm: ContactMaterialCfg = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="cube", material_name="BoxMaterial"),
        entity2=AssetMaterialRef(asset_name="table", material_name="TableMaterial"),
        mode="create",
        parameters=ContactMaterialParametersCfg(
            restitution=0.0,
            friction_coefficient=1.0,
        ),
        friction_model=FrictionModelCfg(),
    )
    finger_cube_cm: ContactMaterialCfg = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="robot", material_name="PandaFingerMaterial"),
        entity2=AssetMaterialRef(asset_name="cube", material_name="BoxMaterial"),
        mode="create",
        parameters=ContactMaterialParametersCfg(
            restitution=0.0,
            friction_coefficient=0.6,
        ),
        friction_model=FrictionModelCfg(),
    )


def test_named_asset_material_refs_create_scene_contact_materials():
    sim_ctx = SimulationContext(
        SimulationCfg(headless=True, render_interval=0),
        agx_args=None,
    )
    scene = None

    try:
        scene = InteractiveScene(
            cfg=_PandaContactSceneCfg(),
            sim_ctx=sim_ctx,
        )

        assert scene.assets["robot"].get_material("PandaFingerMaterial").getName() == "PandaFingerMaterial"
        assert scene.assets["cube"].get_material("BoxMaterial").getName() == "BoxMaterial"
        assert scene.assets["table"].get_material("TableMaterial").getName() == "TableMaterial"
        assert scene.contact_materials["cube_table_cm"].cm is not None
        assert scene.contact_materials["finger_cube_cm"].cm is not None
    finally:
        if scene is not None:
            scene.close()
        sim_ctx.close()


@pytest.mark.parametrize(
    ("cfg", "material_names"),
    (
        (FRANKA_PANDA_CFG, ("PandaFingerMaterial",)),
        (GOFA_5_SCHUNK_EGPC_THIN_FINGER_PAD_CFG, ("SchunkEGPC.FingerMaterial",)),
        (KOMATSU_EXCAVATOR_CFG, ("ExcavatorBucketMaterial", "excavator.ExcavatorTrackMaterial")),
        (KOMATSU_FORWARDER_CFG, ("Forwarder895_TireMaterial", "ForwarderGripperMaterial")),
    ),
)
def test_openplx_robot_material_names_are_collected(cfg, material_names):
    sim_ctx = SimulationContext(
        SimulationCfg(headless=True, render_interval=0),
        agx_args=None,
    )
    robot = None

    try:
        robot_cfg = cfg.copy()
        robot = robot_cfg.class_type(robot_cfg)

        for material_name in material_names:
            assert robot.get_material(material_name).getName() == material_name
    finally:
        if robot is not None:
            robot.close()
        sim_ctx.close()

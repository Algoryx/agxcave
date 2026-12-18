import os

import pytest


if "AGX_DIR" not in os.environ:
    pytest.skip(
        "AGX Dynamics environment is not sourced; set AGX_DIR before running named material integration tests.",
        allow_module_level=True,
    )

from agxcave.agxenvs.assets.Franka.franka import FRANKA_PANDA_CFG
from agxcave.agxenvs.assets.GoFa.gofa import GOFA_5_SCHUNK_EGPC_FINGER2_CFG
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import KOMATSU_EXCAVATOR_CFG
from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895_cfg import KOMATSU_FORWARDER_CFG
from agxcave.agxenvs.assets.asset_cfg import AssetBaseCfg
from agxcave.agxenvs.assets.rigid_body_cfg import BoxRigidBodyCfg
from agxcave.agxenvs.scene import InteractiveScene, InteractiveSceneCfg
from agxcave.agxenvs.scene.materials.contact_material import ContactMaterial
from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    AssetMaterialRef,
    ContactMaterialCfg,
    ContactMaterialParametersCfg,
    FrictionModelCfg,
    ParamDirection,
)
from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.sim.simulation_cfg import SimulationCfg
from agxcave.agxenvs.utils.cleanup import CleanupStack
from agxcave.agxenvs.utils.configclass import configclass


@configclass
class _BoxContactSceneCfg(InteractiveSceneCfg):
    first: BoxRigidBodyCfg = BoxRigidBodyCfg(material_name="FirstMaterial")
    second: BoxRigidBodyCfg = BoxRigidBodyCfg(material_name="SecondMaterial")
    contact: ContactMaterialCfg | None = None


@configclass
class _SharedBoxMaterialSceneCfg(InteractiveSceneCfg):
    first: BoxRigidBodyCfg = BoxRigidBodyCfg(material_name="SharedMaterial")
    second: BoxRigidBodyCfg = BoxRigidBodyCfg(material_name="SharedMaterial")


def test_rigid_bodies_with_same_material_name_share_registered_material(sim_ctx):
    with CleanupStack() as cleanup:
        scene = InteractiveScene(_SharedBoxMaterialSceneCfg(), sim_ctx)
        cleanup.callback(scene.close)
        first = scene.rigid_bodies["first"].get_material("SharedMaterial")
        second = scene.rigid_bodies["second"].get_material("SharedMaterial")

        registered = scene.sim.getMaterialManager().getMaterial("SharedMaterial")
        assert registered is not None, "the scene registers SharedMaterial in the material manager"
        # Compare UUIDs, not identity: separate SWIG proxies can wrap the same native material.
        assert first.getUuid() == second.getUuid()
        assert registered.getUuid() == first.getUuid()


@pytest.mark.parametrize("through_scene", [False, True], ids=["constructor", "scene-class-type"])
@pytest.mark.parametrize("use_factory", [False, True], ids=["friction-model", "friction-factory"])
def test_contact_material_construction_applies_parameters_and_supports_updates(
    sim_ctx, through_scene: bool, use_factory: bool, monkeypatch
):
    class CustomContactMaterial(ContactMaterial):
        def __init__(self, cfg, scene):
            super().__init__(cfg, scene)
            self.initial_restitution = self.contact_material.getRestitution()

    friction_cfg = FrictionModelCfg()
    factory_calls = []

    def friction_factory(scene, *, scale):
        factory_calls.append((scene, scale))
        return friction_cfg.model(friction_cfg.solve)

    if use_factory:
        friction_cfg.factory = friction_factory
        friction_cfg.params = {"scale": 0.5}
    contact_cfg = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="first", material_name="FirstMaterial"),
        entity2=AssetMaterialRef(asset_name="second", material_name="SecondMaterial"),
        parameters=ContactMaterialParametersCfg(restitution=0.25, friction_coefficient=0.6),
        friction_model=friction_cfg,
    )
    scene_cfg = _BoxContactSceneCfg()
    if through_scene:
        contact_cfg.class_type = CustomContactMaterial
        scene_cfg.contact = contact_cfg

    with CleanupStack() as cleanup:
        scene = InteractiveScene(scene_cfg, sim_ctx)
        cleanup.callback(scene.close)
        if through_scene:
            contact = scene.contact_materials["contact"]
            assert isinstance(contact, CustomContactMaterial)
            assert contact.initial_restitution == pytest.approx(0.25)
        else:
            assert contact_cfg.class_type is ContactMaterial
            contact = contact_cfg.class_type(contact_cfg, scene)

        assert contact.contact_material.getRestitution() == pytest.approx(0.25)
        assert contact.contact_material.getFrictionCoefficient() == pytest.approx(0.6)
        assert factory_calls == ([(scene, 0.5)] if use_factory else [])
        original_material = contact.contact_material
        with pytest.raises(AttributeError):
            setattr(contact, "contact_material", original_material)

        updated_parameters = ContactMaterialParametersCfg(restitution=0.75)
        contact.update_parameters(updated_parameters)

        assert contact.contact_material.getRestitution() == pytest.approx(0.75)
        assert contact.contact_material.getFrictionCoefficient() == pytest.approx(0.6)
        assert contact.contact_material is original_material
        assert contact.cfg.parameters is updated_parameters

        # A second wrapper reuses the existing pair.
        configure_cfg = contact_cfg.copy()
        configured = ContactMaterial(configure_cfg, scene)
        assert configured.contact_material.getRestitution() == pytest.approx(0.75)

        def reject_parameters(parameters, material):
            raise RuntimeError("Parameter application failed")

        monkeypatch.setattr(
            "agxcave.agxenvs.scene.materials.material.set_material_parameters_from_cfg", reject_parameters
        )
        with pytest.raises(RuntimeError, match="Parameter application failed"):
            contact.update_parameters(ContactMaterialParametersCfg(restitution=0.5))
        assert contact.cfg.parameters is updated_parameters


@pytest.mark.parametrize("asset_name", ["first", "second"])
def test_contact_material_construction_rejects_unavailable_material(sim_ctx, asset_name):
    with CleanupStack() as cleanup:
        scene = InteractiveScene(_BoxContactSceneCfg(), sim_ctx)
        cleanup.callback(scene.close)
        cfg = ContactMaterialCfg(
            entity1=AssetMaterialRef(asset_name=asset_name, material_name="MissingMaterial"),
            entity2=AssetMaterialRef(asset_name="second", material_name="SecondMaterial"),
            parameters=ContactMaterialParametersCfg(restitution=0.25),
        )
        with pytest.raises(KeyError, match="MissingMaterial"):
            ContactMaterial(cfg, scene)


def test_contact_attenuation_and_directional_friction_compliance(sim_ctx):
    scene = InteractiveScene(_BoxContactSceneCfg(), sim_ctx)
    try:
        contact = ContactMaterial(
            ContactMaterialCfg(
                entity1=AssetMaterialRef(asset_name="first", material_name="FirstMaterial"),
                entity2=AssetMaterialRef(asset_name="second", material_name="SecondMaterial"),
                parameters=ContactMaterialParametersCfg(),
            ),
            scene,
        )
        for dt in (0.01, 0.02):
            scene.sim.setTimeStep(dt)
            contact.update_parameters(
                ContactMaterialParametersCfg(
                    attenuation=7.5,
                    friction_compliance=(
                        (1e-6, ParamDirection.PRIMARY_DIRECTION),
                        (6e-6, ParamDirection.SECONDARY_DIRECTION),
                    ),
                )
            )
            material = contact.contact_material
            assert material.getAttenuation() == pytest.approx(7.5)
            assert material.getFrictionCompliance(ParamDirection.PRIMARY_DIRECTION.value) == pytest.approx(1e-6)
            assert material.getFrictionCompliance(ParamDirection.SECONDARY_DIRECTION.value) == pytest.approx(6e-6)
    finally:
        scene.close()


@pytest.mark.parametrize("existing_pair", [False, True], ids=["create", "reuse"])
def test_contact_material_creates_or_reuses_pair_and_preserves_unspecified_parameters(sim_ctx, existing_pair):
    with CleanupStack() as cleanup:
        scene = InteractiveScene(_BoxContactSceneCfg(), sim_ctx)
        cleanup.callback(scene.close)
        manager = scene.sim.getMaterialManager()
        first = scene.rigid_bodies["first"].get_material("FirstMaterial")
        second = scene.rigid_bodies["second"].get_material("SecondMaterial")
        assert manager.getContactMaterial(first, second) is None
        original = None
        if existing_pair:
            original = manager.getOrCreateContactMaterial(first, second)
            original.setRestitution(0.1)
            original.setFrictionCoefficient(0.8)

        cfg = ContactMaterialCfg(
            entity1=AssetMaterialRef(asset_name="first", material_name="FirstMaterial"),
            entity2=AssetMaterialRef(asset_name="second", material_name="SecondMaterial"),
            parameters=ContactMaterialParametersCfg(restitution=0.25),
        )
        contact = ContactMaterial(cfg, scene)
        assert manager.getContactMaterial(first, second) is not None
        assert contact.contact_material.getRestitution() == pytest.approx(0.25)
        if original is not None:
            # Mutations are visible through the original handle, proving reuse.
            assert original.getRestitution() == pytest.approx(0.25)
            assert contact.contact_material.getFrictionCoefficient() == pytest.approx(0.8)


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
        parameters=ContactMaterialParametersCfg(
            restitution=0.0,
            friction_coefficient=1.0,
        ),
        friction_model=FrictionModelCfg(),
    )
    finger_cube_cm: ContactMaterialCfg = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="robot", material_name="PandaFingerMaterial"),
        entity2=AssetMaterialRef(asset_name="cube", material_name="BoxMaterial"),
        parameters=ContactMaterialParametersCfg(
            restitution=0.0,
            friction_coefficient=0.6,
        ),
        friction_model=FrictionModelCfg(),
    )


def test_named_asset_material_refs_create_scene_contact_materials():
    with CleanupStack() as cleanup:
        sim_ctx = SimulationContext(
            SimulationCfg(headless=True, render_interval=0),
            agx_args=None,
        )
        cleanup.callback(sim_ctx.close)

        scene = InteractiveScene(
            cfg=_PandaContactSceneCfg(),
            sim_ctx=sim_ctx,
        )
        cleanup.callback(scene.close)

        assert scene.articulations["robot"].get_material("PandaFingerMaterial").getName() == "PandaFingerMaterial"
        assert scene.rigid_bodies["cube"].get_material("BoxMaterial").getName() == "BoxMaterial"
        assert scene.rigid_bodies["table"].get_material("TableMaterial").getName() == "TableMaterial"
        assert scene.contact_materials["cube_table_cm"].contact_material is not None
        assert scene.contact_materials["finger_cube_cm"].contact_material is not None


@pytest.mark.parametrize(
    ("cfg", "material_names"),
    (
        (FRANKA_PANDA_CFG, ("PandaFingerMaterial",)),
        (GOFA_5_SCHUNK_EGPC_FINGER2_CFG, ("SchunkEGPC.FingerMaterial",)),
        (KOMATSU_EXCAVATOR_CFG, ("ExcavatorBucketMaterial", "excavator.ExcavatorTrackMaterial")),
        (KOMATSU_FORWARDER_CFG, ("Forwarder895_TireMaterial", "ForwarderGripperMaterial")),
    ),
)
def test_openplx_robot_material_names_are_collected(cfg, material_names):
    with CleanupStack() as cleanup:
        sim_ctx = SimulationContext(
            SimulationCfg(headless=True, render_interval=0),
            agx_args=None,
        )
        cleanup.callback(sim_ctx.close)

        robot_cfg = cfg.copy()
        robot = robot_cfg.class_type(robot_cfg)
        cleanup.callback(robot.close)

        for material_name in material_names:
            assert robot.get_material(material_name).getName() == material_name

from collections import Counter
from pathlib import Path

import pytest

pytest.importorskip("agx")

from agxcave.agxenvs.assets import (
    Articulation,
    ArticulationCfg,
    AssetBaseCfg,
    BoxRigidBodyCfg,
    MeshObject,
    MeshObjectCfg,
    RigidBody,
    RigidBodyCollection,
    RigidBodyCollectionCfg,
)
from agxcave.agxenvs.assets.asset_base import AssetBase
from agxcave.agxenvs.assets.Franka.franka import FRANKA_PANDA_CFG
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.scene import InteractiveScene, InteractiveSceneCfg
from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    AssetMaterialRef,
    ContactMaterialCfg,
    ContactMaterialParametersCfg,
)
from agxcave.agxenvs.mdp.events import sample_reach_target_pos
from agxcave.agxenvs.sensors import Sensor, SensorCfg
from agxcave.agxenvs.utils.configclass import configclass


class _CustomAsset(AssetBase):
    def _initialize_impl(self):
        pass

    def _create_visual(self):
        pass

    def reset(self):
        pass

    def get_material(self, name):
        raise KeyError(name)


class _SceneSensor(Sensor):
    def _initialize_impl(self):
        pass

    def _update_buffers_impl(self):
        pass

    @property
    def data(self):
        return None


class _CustomCollection(RigidBodyCollection):
    pass


@pytest.fixture
def registry_scene(sim_ctx):
    mesh_file = Path(__file__).resolve().parents[1] / "agxcave/agxenvs/assets/convex_stones/convex_rock2.obj"

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        robot: ArticulationCfg = FRANKA_PANDA_CFG
        box: BoxRigidBodyCfg = BoxRigidBodyCfg()
        collection: RigidBodyCollectionCfg = RigidBodyCollectionCfg(
            class_type=_CustomCollection, rigid_bodies={"member": BoxRigidBodyCfg()}
        )
        mesh: MeshObjectCfg = MeshObjectCfg(mesh_file=str(mesh_file))
        custom: AssetBaseCfg = AssetBaseCfg(class_type=_CustomAsset)
        sensor: SensorCfg = SensorCfg(class_type=_SceneSensor)
        contact: ContactMaterialCfg = ContactMaterialCfg(
            entity1=AssetMaterialRef(asset_name="box", material_name="BoxMaterial"),
            entity2=AssetMaterialRef(asset_name="mesh", material_name="MeshObjectMaterial"),
            mode="create",
            parameters=ContactMaterialParametersCfg(restitution=0.25),
        )

    scene = InteractiveScene(SceneCfg(), sim_ctx)
    try:
        yield scene
    finally:
        scene.close()


def test_scene_indexes_top_level_assets_by_runtime_category(registry_scene):
    scene = registry_scene
    assert list(scene.assets) == ["robot", "box", "collection", "mesh", "custom"]
    assert list(scene.articulations) == ["robot"]
    assert list(scene.rigid_bodies) == ["box"]
    assert list(scene.rigid_body_collections) == ["collection"]
    assert list(scene.mesh_objects) == ["mesh"]
    assert list(scene.sensors) == ["sensor"]
    for registry, name, asset_type in (
        (scene.articulations, "robot", Articulation),
        (scene.rigid_bodies, "box", RigidBody),
        (scene.rigid_body_collections, "collection", RigidBodyCollection),
        (scene.mesh_objects, "mesh", MeshObject),
    ):
        assert isinstance(registry[name], asset_type)
        assert registry[name] is scene.assets[name]
        assert scene.get_asset(name) is registry[name]

    assert isinstance(scene.assets["custom"], _CustomAsset)
    assert isinstance(scene.rigid_body_collections["collection"], _CustomCollection)
    assert "member" not in scene.assets
    assert scene.rigid_body_collections["collection"].assets["member"] is not scene.rigid_bodies["box"]
    with pytest.raises(KeyError):
        scene.articulations["box"]


def test_scene_registry_views_are_read_only(registry_scene):
    scene = registry_scene
    for registry in (
        scene.assets,
        scene.articulations,
        scene.rigid_bodies,
        scene.rigid_body_collections,
        scene.mesh_objects,
        scene.sensors,
        scene.contact_materials,
    ):
        name = next(iter(registry))
        with pytest.raises(TypeError):
            registry[name] = registry[name]
        with pytest.raises(TypeError):
            del registry[name]
    for name, value in (("articulations", {}), ("terrain", None), ("target_frame", None), ("contact_materials", {})):
        with pytest.raises(AttributeError):
            setattr(scene, name, value)


def test_runtime_reaching_target_reuses_scene_owned_frame(registry_scene):
    from types import SimpleNamespace

    scene = registry_scene
    env = SimpleNamespace(scene=scene)
    assert scene.target_frame is None

    sample_reach_target_pos(env, position_range={"x": (1.0, 1.0), "y": (2.0, 2.0), "z": (3.0, 3.0)})
    frame = scene.target_frame
    assert frame is not None
    assert frame.getName() == "reach_target_frame"
    assert tuple(frame.getPosition()) == pytest.approx((1.0, 2.0, 3.0))
    assert scene.get_target_frame() is frame

    sample_reach_target_pos(env, position_range={"x": (4.0, 4.0), "y": (5.0, 5.0), "z": (6.0, 6.0)})

    assert scene.target_frame is frame
    assert scene.get_or_create_target_frame() is frame
    assert tuple(frame.getPosition()) == pytest.approx((4.0, 5.0, 6.0))


def test_scene_entity_references_resolve_all_asset_categories_and_sensors(registry_scene):
    scene = registry_scene
    for name in (*scene.assets, *scene.sensors):
        entity = SceneEntityCfg(name=name)
        entity.resolve(scene)
        assert entity._resolved

    with pytest.raises(ValueError, match="Scene has no entity 'missing'.*Available assets:.*Available sensors:"):
        SceneEntityCfg(name="missing").resolve(scene)


def test_scene_lifecycle_visits_each_asset_once_including_collection_members(registry_scene, monkeypatch):
    scene = registry_scene
    calls = []
    participants = dict(scene.assets)
    participants["member"] = scene.rigid_body_collections["collection"].assets["member"]
    participants["sensor"] = scene.sensors["sensor"]
    for name, participant in participants.items():
        for method in ("reset", "close"):
            original = getattr(participant, method)

            def record(name=name, method=method, original=original):
                calls.append((method, name))
                # The fixture performs real cleanup once after patches are restored.
                if method == "reset":
                    return original()

            monkeypatch.setattr(participant, method, record)

    scene.reset()
    scene.close()

    expected = [(method, name) for method in ("reset", "close") for name in (*scene.assets, "sensor")]
    # Members are reset by their collection, never registered again in the scene.
    expected.append(("reset", "member"))
    assert Counter(calls) == Counter(expected)
    top_level_resets = [name for method, name in calls if method == "reset" and name in scene.assets]
    assert top_level_resets == list(scene.assets)

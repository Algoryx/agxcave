from collections import Counter
from dataclasses import fields
from pathlib import Path
from typing import cast

import pytest

pytest.importorskip("agx")

import agxSensor

from agxcave.agxenvs import ManagerBasedEnv, ManagerBasedEnvCfg
from agxcave.agxenvs.assets import (
    Articulation,
    ArticulationCfg,
    AssetBaseCfg,
    BoxRigidBodyCfg,
    MeshRigidBody,
    MeshRigidBodyCfg,
    RigidBody,
    RigidBodyCollection,
    RigidBodyCollectionCfg,
)
from agxcave.agxenvs.assets.asset_base import AssetBase
from agxcave.agxenvs.assets.Franka.franka import FRANKA_PANDA_CFG
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.mdp.actions.actions_cfg import (
    BinaryJointPositionActionCfg,
    JointPositionActionCfg,
    TaskSpacePoseActionCfg,
)
from agxcave.agxenvs.mdp.events import sample_reach_target_pos
from agxcave.agxenvs.scene import FrameCfg, InteractiveScene, InteractiveSceneCfg
from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    AssetMaterialRef,
    ContactMaterialCfg,
    ContactMaterialParametersCfg,
)
from agxcave.agxenvs.sensors import Sensor, SensorCfg
from agxcave.agxenvs.utils.cleanup import CleanupStack
from agxcave.agxenvs.utils.configclass import MISSING, configclass
from agxcave.agxenvs.utils.parse_cfg import load_cfg_from_registry
from agxcave.agxtasks import get_registered_task_ids
from agxcave.agxtasks.WARA.config.wara_task_cfg import (
    VisualObservationsCfg,
    WaraJointSpaceActionEnv,
    WaraTaskSpaceActionEnv,
)


@pytest.mark.parametrize(
    ("cfg_type", "arm_action_type"),
    [(WaraJointSpaceActionEnv, JointPositionActionCfg), (WaraTaskSpaceActionEnv, TaskSpacePoseActionCfg)],
)
def test_wara_observations_preserve_action_initialization(cfg_type, arm_action_type):
    cfg = cfg_type()
    assert isinstance(cfg.observations, VisualObservationsCfg)
    assert isinstance(cfg.actions.arm_action, arm_action_type)
    assert isinstance(cfg.actions.gripper_action, BinaryJointPositionActionCfg)

    other = cfg_type()
    assert other.observations is not cfg.observations
    assert other.actions is not cfg.actions


@pytest.mark.parametrize(
    "task_id",
    ["agxcave/Wara-Challenge-Joint-Space-v1", "agxcave/Wara-Challenge-Task-Space-v1"],
)
def test_wara_scene_configs_do_not_contain_resource_path_helpers(task_id):
    cfg = load_cfg_from_registry(task_id, "env_cfg_entry_point")
    assert isinstance(cfg, ManagerBasedEnvCfg)
    assert "wara_assets" not in vars(cfg.scene)
    assert "skybox_path" not in vars(cfg.scene)


@pytest.mark.parametrize("task_id", get_registered_task_ids())
def test_registered_task_scene_fields_have_construction_handlers(task_id):
    """Load every task config and catch helper values exposed as scene entities."""
    cfg = load_cfg_from_registry(task_id, "env_cfg_entry_point")
    assert isinstance(cfg, ManagerBasedEnvCfg)
    dispatcher = vars(InteractiveScene)["_add_entity"].dispatcher
    unsupported = dispatcher.dispatch(object)
    for config_field in fields(cfg.scene):
        if config_field.name in InteractiveScene._NON_ENTITY_CFG_FIELDS:
            continue
        value = getattr(cfg.scene, config_field.name)
        # Required placeholders are rejected by validation, before registration.
        if value is None or type(value) is type(MISSING):
            continue
        assert dispatcher.dispatch(type(value)) is not unsupported, (
            f"{task_id}: {config_field.name!r} has unsupported config type {type(value).__name__}"
        )


class _CustomAsset(AssetBase):
    def _initialize_impl(self):
        pass

    def _create_visual(self):
        pass

    def add_to_sensor_environment(self, environment: agxSensor.Environment) -> None:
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
def registry_scene_cfg():
    mesh_file = Path(__file__).resolve().parents[1] / "agxcave/agxenvs/assets/convex_stones/convex_rock2.obj"

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        target: FrameCfg = FrameCfg()
        robot: ArticulationCfg = FRANKA_PANDA_CFG
        box: BoxRigidBodyCfg = BoxRigidBodyCfg()
        collection: RigidBodyCollectionCfg = RigidBodyCollectionCfg(
            class_type=_CustomCollection, rigid_bodies={"member": BoxRigidBodyCfg()}
        )
        mesh: MeshRigidBodyCfg = MeshRigidBodyCfg(mesh_file=mesh_file, mesh_type="convex")
        custom: AssetBaseCfg = AssetBaseCfg(class_type=_CustomAsset)
        sensor: SensorCfg = SensorCfg(class_type=_SceneSensor)
        contact: ContactMaterialCfg = ContactMaterialCfg(
            entity1=AssetMaterialRef(asset_name="box", material_name="BoxMaterial"),
            entity2=AssetMaterialRef(asset_name="mesh", material_name="MeshMaterial"),
            parameters=ContactMaterialParametersCfg(restitution=0.25),
        )

    return SceneCfg()


@pytest.fixture
def registry_scene(sim_ctx, registry_scene_cfg):
    with CleanupStack() as cleanup:
        scene = InteractiveScene(registry_scene_cfg, sim_ctx)
        cleanup.callback(scene.close)
        yield scene


def test_scene_indexes_top_level_assets_by_runtime_category(registry_scene):
    scene = registry_scene
    assert list(scene.assets) == ["robot", "box", "collection", "mesh", "custom"]
    assert list(scene.articulations) == ["robot"]
    assert list(scene.rigid_bodies) == ["box", "mesh"]
    assert list(scene.rigid_body_collections) == ["collection"]
    assert list(scene.sensors) == ["sensor"]
    for registry, name, asset_type in (
        (scene.articulations, "robot", Articulation),
        (scene.rigid_bodies, "box", RigidBody),
        (scene.rigid_bodies, "mesh", MeshRigidBody),
        (scene.rigid_body_collections, "collection", RigidBodyCollection),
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
        scene.sensors,
        scene.contact_materials,
        scene.frames,
    ):
        name = next(iter(registry))
        with pytest.raises(TypeError):
            registry[name] = registry[name]
        with pytest.raises(TypeError):
            del registry[name]
    for name, value in (("articulations", {}), ("terrain", None), ("frames", {}), ("contact_materials", {})):
        with pytest.raises(AttributeError):
            setattr(scene, name, value)


def test_runtime_reaching_target_reuses_scene_owned_frame(registry_scene):
    from types import SimpleNamespace

    scene = registry_scene
    env = cast(ManagerBasedEnv, SimpleNamespace(scene=scene))
    frame = scene.frames["target"]

    sample_reach_target_pos(env, position_range={"x": (1.0, 1.0), "y": (2.0, 2.0), "z": (3.0, 3.0)})
    assert frame.observer_frame.getName() == "target"
    assert tuple(frame.get_position()) == pytest.approx((1.0, 2.0, 3.0))

    sample_reach_target_pos(env, position_range={"x": (4.0, 4.0), "y": (5.0, 5.0), "z": (6.0, 6.0)})

    assert scene.frames["target"] is frame
    assert tuple(frame.get_position()) == pytest.approx((4.0, 5.0, 6.0))


def test_scene_entity_references_resolve_all_asset_categories_and_sensors(registry_scene):
    scene = registry_scene
    for name in (*scene.assets, *scene.sensors, *scene.frames):
        entity = SceneEntityCfg(name=name)
        entity.resolve(scene)
        assert entity._resolved

    with pytest.raises(ValueError, match="Scene has no entity 'missing'.*Available assets:.*Available sensors:"):
        SceneEntityCfg(name="missing").resolve(scene)


def test_scene_lifecycle_visits_each_asset_once_including_collection_members(sim_ctx, registry_scene_cfg, monkeypatch):
    cfg = registry_scene_cfg
    calls: list[tuple[str, str]] = []
    participant_names: dict[int, str] = {}

    def record_call(method, original):
        def record(participant, *args):
            name = participant_names.get(id(participant))
            if name is not None:
                calls.append((method, name))
            return original(participant, *args)

        return record

    # Install observers before the scene captures the bound cleanup methods.
    for participant_type in (
        cfg.robot.class_type,
        cfg.box.class_type,
        cfg.collection.class_type,
        cfg.mesh.class_type,
        cfg.custom.class_type,
        cfg.sensor.class_type,
    ):
        monkeypatch.setattr(participant_type, "reset", record_call("reset", participant_type.reset))
        monkeypatch.setattr(participant_type, "close", record_call("close", participant_type.close))
    frame_type = cfg.target.class_type
    monkeypatch.setattr(frame_type, "reset", record_call("reset", frame_type.reset))
    monkeypatch.setattr(frame_type, "set_debug_vis", record_call("set_debug_vis", frame_type.set_debug_vis))

    with CleanupStack() as cleanup:
        scene = InteractiveScene(cfg, sim_ctx)
        cleanup.callback(scene.close)
        participant_names.update((id(asset), name) for name, asset in scene.assets.items())
        participant_names[id(scene.rigid_body_collections["collection"].assets["member"])] = "member"
        participant_names[id(scene.sensors["sensor"])] = "sensor"
        participant_names[id(scene.frames["target"])] = "target"

        scene.reset()
        scene.close()

        expected = [(method, name) for method in ("reset", "close") for name in (*scene.assets, "sensor")]
        expected.extend([("reset", "target"), ("set_debug_vis", "target")])
        # Members reset through their collection.
        expected.append(("reset", "member"))
        assert Counter(calls) == Counter(expected)
        top_level_resets = [name for method, name in calls if method == "reset" and name in scene.assets]
        assert top_level_resets == list(scene.assets)

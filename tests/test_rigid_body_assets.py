import math
from itertools import combinations, product
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
from unittest.mock import patch

import numpy as np
import pytest

pytest.importorskip("agx")

import agx
import agxCollide
import agxSensor
from agxPythonModules.agxRender.environment import simulation

from agxcave.agxenvs.assets.brick_wall.brick_wall import BrickWall
from agxcave.agxenvs.assets.brick_wall.brick_wall_cfg import BrickWallCfg
from agxcave.agxenvs.assets.pile import Pile
from agxcave.agxenvs.assets.pile_cfg import PileCfg
from agxcave.agxenvs.assets.rigid_body import (
    BoxRigidBody,
    CapsuleRigidBody,
    CylinderRigidBody,
    MeshRigidBody,
    SphereRigidBody,
)
from agxcave.agxenvs.assets.rigid_body_cfg import (
    BoxRigidBodyCfg,
    CapsuleRigidBodyCfg,
    CylinderRigidBodyCfg,
    MeshRigidBodyCfg,
    SphereRigidBodyCfg,
)
from agxcave.agxenvs.assets.rigid_body_collection_cfg import RigidBodyCollection, RigidBodyCollectionCfg
from agxcave.agxenvs.assets.wood_logs.wood_log import MultiSquareLog
from agxcave.agxenvs.assets.wood_logs.wood_log_cfg import MultiSquareLogCfg
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.mdp.events import randomize_asset_geometry
from agxcave.agxenvs.relaxation_cfg import RelaxationCfg, RelaxedBodyCfg
from agxcave.agxenvs.utils.cleanup import CleanupStack


@pytest.mark.parametrize("cfg_type", [BoxRigidBodyCfg, MultiSquareLogCfg])
@pytest.mark.parametrize("texture", [None, "", "bark.jpg", Path("bark.jpg")])
def test_rigid_body_texture_overrides_normalize_paths(cfg_type, texture):
    cfg = cfg_type()
    cfg.from_dict({"texture_file": texture})
    assert cfg.texture_file == (Path(texture) if texture else None)


def test_box_rigid_body_creation(application):
    cfg = BoxRigidBodyCfg(
        name="box",
        size=(0.2, 0.3, 0.4),
        init_state=BoxRigidBodyCfg.InitialStateCfg(pos=(1.0, 2.0, 3.0)),
    )
    with CleanupStack() as cleanup:
        asset = BoxRigidBody(cfg)
        cleanup.callback(asset.close)

        assert asset.body is not None
        assert asset.body.getName() == "box"
        assert len(asset.body.getGeometries()) == 1


def test_box_rigid_body_relaxation_status_uses_relaxation_cfg(application):
    cfg = BoxRigidBodyCfg(
        name="relaxed_box",
        size=(0.2, 0.3, 0.4),
        relaxation=RelaxationCfg(),
    )
    with CleanupStack() as cleanup:
        asset = BoxRigidBody(cfg)
        cleanup.callback(asset.close)
        asset.body.setVelocity(agx.Vec3(0.01, 0.0, 0.0))
        asset.body.setAngularVelocity(agx.Vec3(0.0, 0.02, 0.0))

        status = asset.reset_relaxation_status()

        assert status.relaxed is True
        assert status.name == "relaxed_box"
        assert status.reason is None
        assert status.metrics is not None
        assert status.metrics["relaxed_box.linear_velocity"] == pytest.approx(0.01)
        assert status.metrics["relaxed_box.angular_velocity"] == pytest.approx(0.02)


def test_box_rigid_body_relaxation_status_can_override_velocity_thresholds(application):
    cfg = BoxRigidBodyCfg(
        name="relaxed_box",
        size=(0.2, 0.3, 0.4),
        relaxation=RelaxationCfg(
            bodies=(
                RelaxedBodyCfg(
                    body="relaxed_box",
                    max_linear_velocity=0.02,
                    max_angular_velocity=0.02,
                ),
            ),
        ),
    )
    with CleanupStack() as cleanup:
        asset = BoxRigidBody(cfg)
        cleanup.callback(asset.close)
        asset.body.setVelocity(agx.Vec3(0.03, 0.0, 0.0))
        asset.body.setAngularVelocity(agx.Vec3(0.0, 0.01, 0.0))

        status = asset.reset_relaxation_status()

        assert status.relaxed is False
        assert status.reason == "velocity thresholds exceeded: relaxed_box.linear_velocity"
        assert status.metrics is not None
        assert status.metrics["relaxed_box.linear_velocity"] == pytest.approx(0.03)
        assert status.metrics["relaxed_box.angular_velocity"] == pytest.approx(0.01)


def test_box_rigid_body_relaxation_status_rejects_unknown_body(application):
    cfg = BoxRigidBodyCfg(
        name="relaxed_box",
        size=(0.2, 0.3, 0.4),
        relaxation=RelaxationCfg(
            bodies=(RelaxedBodyCfg(body="other_body"),),
        ),
    )
    with CleanupStack() as cleanup:
        asset = BoxRigidBody(cfg)
        cleanup.callback(asset.close)

        with pytest.raises(
            RuntimeError,
            match="Rigid body assets only supports relaxation of themselves, i.e. 'other_body' should be changed to 'relaxed_box'.",
        ):
            asset.reset_relaxation_status()


def test_sphere_rigid_body_creation(application):
    cfg = SphereRigidBodyCfg(
        name="sphere",
        radius=0.1,
    )
    with CleanupStack() as cleanup:
        asset = SphereRigidBody(cfg)
        cleanup.callback(asset.close)

        assert asset.body is not None
        assert asset.body.getName() == "sphere"
        assert len(asset.body.getGeometries()) == 1


def test_cylinder_rigid_body_creation(application):
    cfg = CylinderRigidBodyCfg(
        name="cylinder",
        radius=0.05,
        height=0.2,
    )
    with CleanupStack() as cleanup:
        asset = CylinderRigidBody(cfg)
        cleanup.callback(asset.close)

        assert asset.body is not None
        assert asset.body.getName() == "cylinder"
        assert len(asset.body.getGeometries()) == 1


def test_capsule_rigid_body_creation(application):
    cfg = CapsuleRigidBodyCfg(
        name="capsule",
        radius=0.04,
        height=0.3,
    )
    with CleanupStack() as cleanup:
        asset = CapsuleRigidBody(cfg)
        cleanup.callback(asset.close)

        assert asset.body is not None
        assert asset.body.getName() == "capsule"
        assert len(asset.body.getGeometries()) == 1


@pytest.mark.parametrize("mesh_type", [None, "trimesh", "convex"])
def test_mesh_rigid_body_creation(application, mesh_type: Literal["trimesh", "convex"] | None):
    mesh_path = Path(__file__).resolve().parents[1] / "agxcave/agxenvs/assets/convex_stones/convex_rock2.obj"
    cfg = MeshRigidBodyCfg(
        name="mesh",
        mesh_file=mesh_path,
    )
    if mesh_type is not None:
        cfg.mesh_type = mesh_type
    with CleanupStack() as cleanup:
        asset = MeshRigidBody(cfg)
        cleanup.callback(asset.close)

        assert asset.body is not None
        assert asset.body.getName() == "mesh"
        assert len(asset.body.getGeometries()) == 1
        shape = asset.body.getGeometries()[0].getShapes()[0]
        if mesh_type == "convex":
            assert shape.asConvex() is not None
        else:
            assert shape.asTrimesh() is not None
        assert shape.getRenderData() is not None


@pytest.mark.parametrize("mesh_type", ["trimesh", "convex"])
@pytest.mark.parametrize("separate_visual", [False, True])
@pytest.mark.parametrize("enable_collisions", [False, True])
@pytest.mark.parametrize("with_sensor_environment", [False, True])
def test_mesh_rigid_body_randomization_preserves_settings_and_updates_mass(
    application,
    tmp_path,
    mesh_type: Literal["trimesh", "convex"],
    separate_visual,
    enable_collisions,
    with_sensor_environment,
):
    mesh_file = tmp_path / "tetrahedron.obj"
    mesh_file.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n")
    replacement_file = tmp_path / "replacement.obj"
    replacement_file.write_text(mesh_file.read_text())
    cfg = MeshRigidBodyCfg(
        name="mesh",
        mesh_file=mesh_file,
        visual_mesh_file=mesh_file if separate_visual else None,
        mesh_type=mesh_type,
        scale=(2.0, 3.0, 4.0),
        density=1200.0,
        enable_collisions=enable_collisions,
        init_state=MeshRigidBodyCfg.InitialStateCfg(pos=(1.0, 2.0, 3.0)),
    )
    with CleanupStack() as cleanup:
        asset = MeshRigidBody(cfg)
        cleanup.callback(asset.close)
        geometry = asset.body.getGeometries()[0]
        original_shape = agxCollide.ShapeRef(geometry.getShapes()[0])
        assert agxSensor.Environment.get(asset.sim) is None
        sensor_environment = None
        if with_sensor_environment:
            sensor_environment = agxSensor.Environment.getOrCreate(asset.sim)
            assert sensor_environment is not None
            asset.add_to_sensor_environment(sensor_environment)
        assert asset.body.getMassProperties().getMass() == pytest.approx(4800.0)

        env = SimpleNamespace(scene=SimpleNamespace(rigid_bodies={"mesh": asset}))
        mesh_paths = [mesh_file, replacement_file]
        with (
            patch("agxcave.agxenvs.mdp.events.random.choice", return_value=replacement_file) as choose_mesh,
            patch("agxcave.agxenvs.mdp.events.random.uniform", return_value=2.0) as sample_scale,
            patch.object(asset, "replace_mesh", wraps=asset.replace_mesh) as replace_mesh,
        ):
            randomize_asset_geometry(env, SceneEntityCfg(name="mesh"), mesh_paths, scale_range=(1.0, 3.0))
            choose_mesh.assert_called_once_with(mesh_paths)
            sample_scale.assert_called_once_with(1.0, 3.0)
            replace_mesh.assert_called_once_with(replacement_file, replacement_file, (2.0, 2.0, 2.0))

        shape = agxCollide.ShapeRef(geometry.getShapes()[0])
        assert (shape.asConvex() if mesh_type == "convex" else shape.asTrimesh()) is not None
        assert shape.getRenderData() is not None
        assert geometry.getMaterial() == asset.get_material(cfg.material_name)
        assert geometry.getEnableCollisions() is enable_collisions
        if sensor_environment is not None:
            assert not sensor_environment.remove(original_shape.get()), "Original mesh is still registered"
        assert asset.body.getMassProperties().getMass() == pytest.approx(1600.0)
        assert tuple(asset.body.getPosition()) == pytest.approx((1.0, 2.0, 3.0))

        asset.replace_mesh(mesh_file, mesh_file, (2.0, 3.0, 4.0))
        if sensor_environment is None:
            assert agxSensor.Environment.get(asset.sim) is None
        else:
            assert not sensor_environment.remove(shape.get()), "First replacement mesh is still registered"
            assert sensor_environment.remove(geometry) is enable_collisions
        assert asset.body.getMassProperties().getMass() == pytest.approx(4800.0)
        asset.set_root_pose((4.0, 5.0, 6.0), (0.0, 0.0, 0.0, 1.0))
        asset.set_root_velocity((1.0, 2.0, 3.0), (4.0, 5.0, 6.0))
        asset.reset()
        assert tuple(asset.body.getPosition()) == pytest.approx((1.0, 2.0, 3.0))
        assert tuple(asset.body.getVelocity()) == pytest.approx((0.0, 0.0, 0.0))
        assert tuple(asset.body.getAngularVelocity()) == pytest.approx((0.0, 0.0, 0.0))


def test_rigid_body_collection_creation(sim_ctx):
    before = len(sim_ctx.sim.getRigidBodies())
    a_cfg = SphereRigidBodyCfg(
        name="a",
        radius=0.1,
    )
    b_cfg = CylinderRigidBodyCfg(
        name="b",
        radius=0.05,
        height=0.2,
    )
    cfg = RigidBodyCollectionCfg(
        rigid_bodies={"a": a_cfg, "b": b_cfg},
    )
    with CleanupStack() as cleanup:
        collection = RigidBodyCollection(cfg)
        cleanup.callback(collection.close)

        assert set(collection.assets.keys()) == {"a", "b"}
        assert set(collection.bodies.keys()) == {"a", "b"}
        assert collection.get_material("SphereMaterial") is not None
        assert collection.get_material("CylinderMaterial") is not None

        with pytest.raises(TypeError):
            collection.get_material()  # type: ignore[call-arg] - ignore intentional wrong call

    assert len(sim_ctx.sim.getRigidBodies()) == before


def test_collection_closes_remaining_children_and_removes_assembly_on_close_error(sim_ctx, monkeypatch):
    closed = []

    def close(asset):
        closed.append(asset.cfg.name)
        if asset.cfg.name == "second":
            raise RuntimeError("child close failed")

    monkeypatch.setattr(SphereRigidBody, "close", close)
    cfg = RigidBodyCollectionCfg(rigid_bodies={"first": SphereRigidBodyCfg(), "second": SphereRigidBodyCfg()})
    before = len(sim_ctx.sim.getRigidBodies())
    with CleanupStack() as cleanup:
        collection = RigidBodyCollection(cfg)
        cleanup.callback(collection.close)
        assert len(sim_ctx.sim.getRigidBodies()) == before + 2
        with pytest.raises(RuntimeError, match="child close failed"):
            collection.close()

    assert closed == ["second", "first"]
    assert len(sim_ctx.sim.getRigidBodies()) == before


def test_collection_cleans_up_earlier_children_when_construction_fails(sim_ctx, monkeypatch):
    closed = []
    monkeypatch.setattr(SphereRigidBody, "close", lambda asset: closed.append(asset.cfg.name))

    def fail_geometry(self):
        raise RuntimeError("box creation failed")

    monkeypatch.setattr(BoxRigidBody, "_build_geometry", fail_geometry)
    cfg = RigidBodyCollectionCfg(rigid_bodies={"first": SphereRigidBodyCfg(), "second": BoxRigidBodyCfg()})
    before = len(sim_ctx.sim.getRigidBodies())
    with CleanupStack() as cleanup, pytest.raises(RuntimeError, match="box creation failed"):
        collection = RigidBodyCollection(cfg)
        cleanup.callback(collection.close)

    assert closed == ["first"]
    assert len(sim_ctx.sim.getRigidBodies()) == before


def test_rigid_body_collection_registers_each_collision_geometry_once(sim_ctx, monkeypatch):
    registration_attempts = []
    add = agxSensor.Environment.add

    def record_add(environment, geometry):
        registration_attempts.append(geometry.getUuid())
        return add(environment, geometry)

    # Count attempts because the final environment can hide duplicate additions.
    monkeypatch.setattr(agxSensor.Environment, "add", record_add)
    collection = RigidBodyCollection(
        RigidBodyCollectionCfg(
            rigid_bodies={
                "box": BoxRigidBodyCfg(size=(0.2, 0.3, 0.4)),
                "sphere": SphereRigidBodyCfg(radius=0.1),
            },
        ),
    )
    try:
        environment = agxSensor.Environment.getOrCreate(sim_ctx.sim)
        assert environment is not None
        collection.add_to_sensor_environment(environment)

        box_geometry = collection.bodies["box"].getGeometries()[0]
        sphere_geometry = collection.bodies["sphere"].getGeometries()[0]
        assert len(registration_attempts) == 2
        assert registration_attempts.count(box_geometry.getUuid()) == 1
        assert registration_attempts.count(sphere_geometry.getUuid()) == 1
    finally:
        collection.close()


def test_pile_spawns_clipped_positions_in_its_rotated_local_frame(application):
    cfg = PileCfg(
        object_cfg=SphereRigidBodyCfg(name="part", radius=0.1),
        num_objects=1,
        init_state=PileCfg.InitialStateCfg(
            pos=(1.0, 2.0, 3.0),
            rot=(0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)),
        ),
        sigma_pos=(10.0, 10.0, 10.0),
        position_bounds=((1.0, 1.0), (0.0, 0.0), (0.0, 0.0)),
    )

    with CleanupStack() as cleanup:
        pile = Pile(cfg)
        cleanup.callback(pile.close)

        # Fixed local bounds clip every sample to (1, 0, 0). The pile's 90 deg Z
        # rotation maps that offset to (0, 1, 0) in world coordinates.
        assert tuple(pile.bodies["part_000"].getPosition()) == pytest.approx((1.0, 3.0, 3.0))


def test_pile_retries_intersections_and_allows_touching(application, monkeypatch):
    cfg = PileCfg(object_cfg=SphereRigidBodyCfg(name="part", radius=0.1), num_objects=2)
    rotation = (0.0, 0.0, 0.0, 1.0)
    offsets = iter([0.0, 0.0, 0.2, 0.2, 0.15, 0.5])
    monkeypatch.setattr(Pile, "_sample_pose", lambda self: ((next(offsets), 0.0, 0.0), rotation))

    with CleanupStack() as cleanup:
        pile = Pile(cfg)
        cleanup.callback(pile.close)
        first, second = pile.bodies.values()
        assert set(pile.bodies) == {"part_000", "part_001"}
        assert first.getPosition().x() == 0.0
        assert second.getPosition().x() == 0.2
        assert cfg.rigid_bodies == {}
        assert pile.assets["part_001"].cfg.init_state == cfg.object_cfg.init_state

        # The first body may take the second body's old position on reset.
        second.setVelocity(agx.Vec3(1.0, 0.0, 0.0))
        pile.reset()
        assert first.getPosition().x() == 0.2
        assert second.getPosition().x() == 0.5
        assert second.getVelocity().length() == 0.0


@pytest.mark.parametrize(("tolerance", "expected_x"), [(0.0, 0.3), (0.01, 0.195)])
def test_pile_respects_penetration_tolerance_on_creation_and_reset(application, monkeypatch, tolerance, expected_x):
    cfg = PileCfg(object_cfg=SphereRigidBodyCfg(radius=0.1), num_objects=2, penetration_tolerance=tolerance)
    rotation = (0.0, 0.0, 0.0, 1.0)
    # The second sphere overlaps the first by 5 mm at its first candidate position.
    offsets = iter([0.0, 0.195, 0.3])
    monkeypatch.setattr(Pile, "_sample_pose", lambda self: ((next(offsets), 0.0, 0.0), rotation))

    with CleanupStack() as cleanup:
        pile = Pile(cfg)
        cleanup.callback(pile.close)
        assert [body.getPosition().x() for body in pile.bodies.values()] == pytest.approx([0.0, expected_x])
        offsets = iter([0.0, 0.195, 0.3])
        pile.reset()
        assert [body.getPosition().x() for body in pile.bodies.values()] == pytest.approx([0.0, expected_x])


def test_pile_restarts_when_first_box_blocks_both_ends(application, monkeypatch):
    cfg = PileCfg(object_cfg=BoxRigidBodyCfg(size=(0.4, 0.1, 0.1)), num_objects=2, max_placement_attempts=2)
    rotation = (0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5))
    offsets = iter([0.0, -0.3, 0.3, -0.3, 0.3])
    monkeypatch.setattr(Pile, "_sample_pose", lambda self: ((0.0, next(offsets), 0.0), rotation))

    with CleanupStack() as cleanup:
        pile = Pile(cfg)
        cleanup.callback(pile.close)
        assert [body.getPosition().y() for body in pile.bodies.values()] == pytest.approx([-0.3, 0.3])


@pytest.mark.parametrize("fail_on_reset_overlap", [True, False])
def test_impossible_pile_leaves_no_bodies_in_simulation(application, fail_on_reset_overlap, monkeypatch):
    closed = []
    monkeypatch.setattr(SphereRigidBody, "close", lambda asset: closed.append(asset.cfg.name))
    cfg = PileCfg(
        name="crowded",
        object_cfg=SphereRigidBodyCfg(radius=0.1),
        num_objects=2,
        max_placement_attempts=2,
        max_arrangements=4,
        fail_on_reset_overlap=fail_on_reset_overlap,
    )
    before = len(simulation().getRigidBodies())
    with patch.object(Pile, "_sample_pose", return_value=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))) as sample:
        with CleanupStack() as cleanup, pytest.raises(RuntimeError, match="crowded.*4 arrangements.*position_bounds"):
            pile = Pile(cfg)
            cleanup.callback(pile.close)
    # Each arrangement places the first body once, then exhausts the second body's attempts.
    assert sample.call_count == cfg.max_arrangements * (1 + cfg.max_placement_attempts)
    assert closed == ["object_001", "object_000"]
    assert len(simulation().getRigidBodies()) == before
    assert cfg.rigid_bodies == {}


def _pile_geometry_bounds(pile: Pile):
    bounds = (geometry.getBoundingVolume() for body in pile.bodies.values() for geometry in body.getGeometries())
    return [(tuple(bound.min()), tuple(bound.max())) for bound in bounds]


def test_failed_pile_reset_restores_the_original_arrangement(application, monkeypatch):
    cfg = PileCfg(object_cfg=SphereRigidBodyCfg(radius=0.1), num_objects=2, max_placement_attempts=1)
    template = cfg.copy()
    rotation = (0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5))
    poses = iter([((x, 0.0, 0.0), rotation) for x in (-0.5, 0.5, -0.3, 0.3)])
    overlapping_pose = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    monkeypatch.setattr(Pile, "_sample_pose", lambda self: next(poses, overlapping_pose))

    with CleanupStack() as cleanup:
        pile = Pile(cfg)
        cleanup.callback(pile.close)
        initial = [body.getTransform() for body in pile.bodies.values()]
        initial_bounds = _pile_geometry_bounds(pile)
        assert cfg == template
        assert all(asset.cfg.init_state == template.object_cfg.init_state for asset in pile.assets.values())

        pile.reset()
        assert [body.getPosition().x() for body in pile.bodies.values()] == pytest.approx([-0.3, 0.3])
        assert cfg == template

        with pytest.raises(RuntimeError, match="without overlap"):
            pile.reset()
        assert [body.getPosition().x() for body in pile.bodies.values()] == [-0.5, 0.5]
        assert _pile_geometry_bounds(pile) == initial_bounds
        for body, transform in zip(pile.bodies.values(), initial, strict=True):
            assert agx.equivalent(body.getTransform(), transform)
        assert cfg == template


def test_pile_can_reuse_initial_arrangement_for_one_reset(application, monkeypatch, caplog):
    cfg = PileCfg(
        name="parts",
        object_cfg=SphereRigidBodyCfg(radius=0.1),
        num_objects=2,
        max_placement_attempts=1,
        max_arrangements=1,
        fail_on_reset_overlap=False,
    )
    rotation = (0.0, 0.0, 0.0, 1.0)
    offsets = iter([-0.5, 0.5, 0.0, 0.0, -0.3, 0.3])
    monkeypatch.setattr(Pile, "_sample_pose", lambda self: ((next(offsets), 0.0, 0.0), rotation))

    with CleanupStack() as cleanup:
        pile = Pile(cfg)
        cleanup.callback(pile.close)
        first, second = pile.bodies.values()
        first.setVelocity(agx.Vec3(1.0, 0.0, 0.0))
        initial_bounds = _pile_geometry_bounds(pile)

        pile.reset()
        assert (first.getPosition().x(), second.getPosition().x()) == (-0.5, 0.5)
        assert _pile_geometry_bounds(pile) == initial_bounds
        assert first.getVelocity().length() == 0.0
        assert "pile 'parts'" in caplog.text
        assert "Restored the initial pile arrangement" in caplog.text

        pile.reset()
        assert (first.getPosition().x(), second.getPosition().x()) == pytest.approx((-0.3, 0.3))


def test_pile_reset_fallback_propagates_unexpected_errors(application):
    cfg = PileCfg(object_cfg=SphereRigidBodyCfg(radius=0.1), fail_on_reset_overlap=False)
    with CleanupStack() as cleanup:
        pile = Pile(cfg)
        cleanup.callback(pile.close)
        with patch.object(Pile, "_sample_pose", side_effect=RuntimeError("sampling failed")):
            with pytest.raises(RuntimeError, match="sampling failed"):
                pile.reset()


def test_pile_ignores_disabled_collision_geometry(application):
    cfg = PileCfg(object_cfg=SphereRigidBodyCfg(enable_collisions=False), num_objects=2)

    with CleanupStack() as cleanup:
        pile = Pile(cfg)
        cleanup.callback(pile.close)
        assert [body.getPosition().length() for body in pile.bodies.values()] == [0.0, 0.0]


def test_wara_pile_avoids_intersections_on_spawn_and_seeded_resets(application, monkeypatch):
    from agxcave.agxtasks.WARA.config.wara_task_cfg import WaraChallengeSceneCfg

    rng = np.random.RandomState(30)
    monkeypatch.setattr(np.random, "normal", rng.normal)

    with CleanupStack() as cleanup:
        pile = Pile(WaraChallengeSceneCfg().pile_part_d_rack_middle)
        cleanup.callback(pile.close)
        initial = [tuple(body.getPosition()) for body in pile.bodies.values()]
        assert len(initial) == 3
        for seed in (None, 0, 1, 30):
            if seed is not None:
                rng.seed(seed)
                pile.reset()
            for a, b in combinations(pile.bodies.values(), 2):
                for g, h in product(a.getGeometries(), b.getGeometries()):
                    if g.getEnableCollisions() and h.getEnableCollisions():
                        contact = agxCollide.GeometryCollider.calculateContacts(g, h)
                        assert all(p.getDepth() <= 1e-6 for p in contact.points())
        assert [tuple(body.getPosition()) for body in pile.bodies.values()] == initial


def test_pile_reset_reapplies_sampled_pose(application):
    with CleanupStack() as cleanup:
        pile = Pile(PileCfg(object_cfg=SphereRigidBodyCfg(name="part", radius=0.1)))
        cleanup.callback(pile.close)
        body = pile.bodies["part_000"]
        body.setPosition(agx.Vec3(1.0, 2.0, 3.0))

        pile.reset()

        # The default zero position standard deviation makes every sampled pose
        # the pile origin, so reset must move the manually displaced body to zero.
        assert tuple(body.getPosition()) == pytest.approx((0.0, 0.0, 0.0))


def test_pile_applies_object_rotation_in_its_rotated_local_frame(application):
    with CleanupStack() as cleanup:
        pile = Pile(
            PileCfg(
                object_cfg=SphereRigidBodyCfg(name="part", radius=0.1),
                init_state=PileCfg.InitialStateCfg(rot=(0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5))),
                object_rot=(0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)),
            )
        )
        cleanup.callback(pile.close)

        rotated_x_axis = pile.bodies["part_000"].getRotation() * agx.Vec3(1.0, 0.0, 0.0)
        assert tuple(rotated_x_axis) == pytest.approx((-1.0, 0.0, 0.0))


def test_pile_cfg_rejects_invalid_sampling_parameters():
    body_cfg = SphereRigidBodyCfg(name="part", radius=0.1)

    with pytest.raises(ValueError, match="max_placement_attempts"):
        PileCfg(object_cfg=body_cfg, max_placement_attempts=0).validate()

    with pytest.raises(ValueError, match="max_arrangements"):
        PileCfg(object_cfg=body_cfg, max_arrangements=0).validate()

    for tolerance in (-1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="penetration_tolerance"):
            PileCfg(object_cfg=body_cfg, penetration_tolerance=tolerance).validate()

    with pytest.raises(ValueError, match="num_objects"):
        PileCfg(object_cfg=body_cfg, num_objects=0).validate()

    with pytest.raises(ValueError, match="sigma_pos"):
        PileCfg(object_cfg=body_cfg, sigma_pos=(0.0, -0.1, 0.0)).validate()

    with pytest.raises(ValueError, match="position_bounds"):
        PileCfg(
            object_cfg=body_cfg,
            position_bounds=((1.0, 0.0), (0.0, 1.0), (0.0, 1.0)),
        ).validate()


def test_log_motion_control_helpers(application):
    cfg = MultiSquareLogCfg(
        diameter=0.2,
        length=1.0,
        num_boxes=3,
    )
    with CleanupStack() as cleanup:
        log = MultiSquareLog(cfg)
        cleanup.callback(log.close)

        log.activate()
        assert log.body.getMotionControl() == agx.RigidBody.DYNAMICS

        log.deactivate()
        assert log.body.getMotionControl() == agx.RigidBody.KINEMATICS


def test_brick_wall_cfg_spawns(application):
    cfg = BrickWallCfg(
        rows=2,
        cols=3,
        box_size=(0.2, 0.1, 0.1),
        origin=(0.0, 0.0, 0.0),
        stagger=True,
        stagger_fraction=0.5,
    )
    with CleanupStack() as cleanup:
        wall = BrickWall(cfg)
        cleanup.callback(wall.close)
        assert len(wall.bodies) == 6

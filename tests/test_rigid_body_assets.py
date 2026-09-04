import os
import math

import pytest

from agxcave.agxenvs.assets.rigid_body_cfg import (
    BoxRigidBodyCfg,
    SphereRigidBodyCfg,
    CylinderRigidBodyCfg,
    CapsuleRigidBodyCfg,
    MeshRigidBodyCfg,
)
from agxcave.agxenvs.assets.rigid_body import (
    BoxRigidBody,
    SphereRigidBody,
    CylinderRigidBody,
    CapsuleRigidBody,
    MeshRigidBody,
)
from agxcave.agxenvs.assets.rigid_body_collection_cfg import RigidBodyCollectionCfg, RigidBodyCollection
from agxcave.agxenvs.assets.pile import Pile
from agxcave.agxenvs.assets.pile_cfg import PileCfg
from agxcave.agxenvs.assets.brick_wall.brick_wall import BrickWall
from agxcave.agxenvs.assets.brick_wall.brick_wall_cfg import BrickWallCfg
from agxcave.agxenvs.assets.wood_logs.log_pile_cfg import WoodLogCfg
from agxcave.agxenvs.assets.wood_logs.wood_log import MultiSquareLog
from agxcave.agxenvs.relaxation_cfg import RelaxedBodyCfg, RelaxationCfg

try:
    import agx  # noqa: F401
except Exception as exc:  # pragma: no cover
    raise RuntimeError(
        "AGX Dynamics bindings are required for tests in test_rigid_body_assets.py. "
        "Install AGX and ensure the environment is configured."
    ) from exc


def test_box_rigid_body_creation(application):
    cfg = BoxRigidBodyCfg(
        name="box",
        size=(0.2, 0.3, 0.4),
        init_state=BoxRigidBodyCfg.InitialStateCfg(pos=(1.0, 2.0, 3.0)),
    )
    asset = BoxRigidBody(cfg)

    assert asset.body is not None
    assert asset.body.getName() == "box"
    assert len(asset.body.getGeometries()) == 1  # type: ignore


def test_box_rigid_body_relaxation_status_uses_relaxation_cfg(application):
    cfg = BoxRigidBodyCfg(
        name="relaxed_box",
        size=(0.2, 0.3, 0.4),
        relaxation=RelaxationCfg(),
    )
    asset = BoxRigidBody(cfg)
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
    asset = BoxRigidBody(cfg)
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
    asset = BoxRigidBody(cfg)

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
    asset = SphereRigidBody(cfg)

    assert asset.body is not None
    assert asset.body.getName() == "sphere"
    assert len(asset.body.getGeometries()) == 1  # type: ignore


def test_rigid_body_clone_copies_body_state_and_material(application):
    source = SphereRigidBody(
        SphereRigidBodyCfg(
            name="source",
            radius=0.1,
            material_name="CloneMaterial",
            density=750.0,
            motion_control="kinematics",
            init_state=SphereRigidBodyCfg.InitialStateCfg(
                pos=(1.0, 2.0, 3.0),
                rot=(0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)),
                lin_vel=(0.1, 0.2, 0.3),
                ang_vel=(0.4, 0.5, 0.6),
            ),
        )
    )
    clone = source.clone(
        SphereRigidBodyCfg(
            name="clone",
            radius=0.1,
            material_name="CloneMaterial",
            density=750.0,
            motion_control="kinematics",
            init_state=SphereRigidBodyCfg.InitialStateCfg(
                pos=(-1.0, -2.0, -3.0),
                lin_vel=(-0.1, -0.2, -0.3),
                ang_vel=(-0.4, -0.5, -0.6),
            ),
        )
    )

    assert clone.body is not source.body
    assert clone.body.getName() == "clone"
    assert clone.body.getMotionControl() == agx.RigidBody.KINEMATICS
    assert tuple(clone.body.getPosition()) == pytest.approx((-1.0, -2.0, -3.0))
    assert tuple(clone.body.getRotation()) == pytest.approx((0.0, 0.0, 0.0, 1.0))
    assert tuple(clone.body.getVelocity()) == pytest.approx((-0.1, -0.2, -0.3))
    assert tuple(clone.body.getAngularVelocity()) == pytest.approx((-0.4, -0.5, -0.6))
    assert len(clone.body.getGeometries()) == len(source.body.getGeometries())  # type: ignore
    assert clone.body.getMassProperties().getMass() == pytest.approx(source.body.getMassProperties().getMass())

    source_geometry = next(iter(source.body.getGeometries()))
    clone_geometry = next(iter(clone.body.getGeometries()))
    assert clone_geometry.getEnableCollisions() == source_geometry.getEnableCollisions()
    assert clone_geometry.getMaterial().getName() == source_geometry.getMaterial().getName()
    assert clone.get_material("CloneMaterial").getBulkMaterial().getDensity() == pytest.approx(750.0)


def test_rigid_body_clone_runs_subclass_constructor(application):
    source = MultiSquareLog(
        WoodLogCfg(
            class_type=MultiSquareLog,
            diameter=0.2,
            length=1.0,
            num_boxes=3,
        )
    )

    clone = source.clone(
        WoodLogCfg(
            class_type=MultiSquareLog,
            diameter=0.4,
            length=2.0,
            num_boxes=4,
        )
    )

    assert isinstance(clone, MultiSquareLog)
    assert clone.diameter == 0.4
    assert clone.length == 2.0
    assert len(clone.body.getGeometries()) == len(source.body.getGeometries())


def test_cylinder_rigid_body_creation(application):
    cfg = CylinderRigidBodyCfg(
        name="cylinder",
        radius=0.05,
        height=0.2,
    )
    asset = CylinderRigidBody(cfg)

    assert asset.body is not None
    assert asset.body.getName() == "cylinder"
    assert len(asset.body.getGeometries()) == 1  # type: ignore


def test_capsule_rigid_body_creation(application):
    cfg = CapsuleRigidBodyCfg(
        name="capsule",
        radius=0.04,
        height=0.3,
    )
    asset = CapsuleRigidBody(cfg)

    assert asset.body is not None
    assert asset.body.getName() == "capsule"
    assert len(asset.body.getGeometries()) == 1  # type: ignore


def test_mesh_rigid_body_creation(application):
    mesh_path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "agxcave",
        "agxenvs",
        "assets",
        "convex_stones",
        "convex_rock2.obj",
    )
    cfg = MeshRigidBodyCfg(
        name="mesh",
        mesh_file=os.path.abspath(mesh_path),
    )
    asset = MeshRigidBody(cfg)

    assert asset.body is not None
    assert asset.body.getName() == "mesh"
    assert len(asset.body.getGeometries()) == 1  # type: ignore


def test_rigid_body_collection_creation(application):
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
    collection = RigidBodyCollection(cfg)

    assert set(collection.assets.keys()) == {"a", "b"}
    assert set(collection.bodies.keys()) == {"a", "b"}
    assert collection.get_material("SphereMaterial") is not None
    assert collection.get_material("CylinderMaterial") is not None

    with pytest.raises(TypeError):
        collection.get_material()


def test_pile_spawns_clipped_positions_in_its_rotated_local_frame(application):
    half_sqrt = math.sqrt(0.5)
    cfg = PileCfg(
        object_cfg=SphereRigidBodyCfg(name="part", radius=0.1),
        num_objects=2,
        init_state=PileCfg.InitialStateCfg(
            pos=(1.0, 2.0, 3.0),
            rot=(0.0, 0.0, half_sqrt, half_sqrt),
        ),
        sigma_pos=(10.0, 10.0, 10.0),
        position_bounds=((1.0, 1.0), (0.0, 0.0), (0.0, 0.0)),
    )

    pile = Pile(cfg)

    assert set(pile.bodies) == {"part_000", "part_001"}
    for body in pile.bodies.values():
        assert tuple(body.getPosition()) == pytest.approx((1.0, 3.0, 3.0))

    pile.reset()
    for body in pile.bodies.values():
        assert tuple(body.getPosition()) == pytest.approx((1.0, 3.0, 3.0))


def test_pile_applies_object_rotation_in_its_rotated_local_frame(application):
    half_sqrt = math.sqrt(0.5)
    pile = Pile(
        PileCfg(
            object_cfg=SphereRigidBodyCfg(name="part", radius=0.1),
            init_state=PileCfg.InitialStateCfg(rot=(0.0, 0.0, half_sqrt, half_sqrt)),
            object_rot=(0.0, 0.0, half_sqrt, half_sqrt),
        )
    )

    rotated_x_axis = pile.bodies["part_000"].getRotation() * agx.Vec3(1.0, 0.0, 0.0)
    assert tuple(rotated_x_axis) == pytest.approx((-1.0, 0.0, 0.0))


def test_pile_cfg_rejects_invalid_sampling_parameters():
    body_cfg = SphereRigidBodyCfg(radius=0.1)

    with pytest.raises(ValueError, match="num_objects"):
        PileCfg(object_cfg=body_cfg, num_objects=0).validate()

    with pytest.raises(ValueError, match="sigma_pos"):
        PileCfg(object_cfg=body_cfg, sigma_pos=(0.0, -0.1, 0.0)).validate()

    with pytest.raises(ValueError, match="object_rot"):
        PileCfg(object_cfg=body_cfg, object_rot=(0.0, 0.0, 0.0)).validate()

    with pytest.raises(ValueError, match="position_bounds"):
        PileCfg(
            object_cfg=body_cfg,
            position_bounds=((1.0, 0.0), (0.0, 1.0), (0.0, 1.0)),
        ).validate()


def test_pile_resamples_object_poses_on_reset(application, monkeypatch):
    samples = iter(
        (
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.2, 0.0, 0.0),
            (0.0, 0.0, 0.0),
        )
    )
    monkeypatch.setattr("agxcave.agxenvs.assets.pile.np.random.normal", lambda *_: next(samples))
    pile = Pile(PileCfg(object_cfg=SphereRigidBodyCfg(radius=0.1)))

    pile.reset()

    assert tuple(pile.bodies["object_000"].getPosition()) == pytest.approx((0.2, 0.0, 0.0))


def test_pile_clones_the_first_body_for_additional_objects(application, monkeypatch):
    clone_calls = 0
    original_clone = SphereRigidBody.clone

    def count_clone(self, cfg):
        nonlocal clone_calls
        clone_calls += 1
        return original_clone(self, cfg)

    monkeypatch.setattr(SphereRigidBody, "clone", count_clone)

    pile = Pile(PileCfg(object_cfg=SphereRigidBodyCfg(radius=0.1), num_objects=3))

    assert clone_calls == 2
    assert len({id(body) for body in pile.bodies.values()}) == 3


def test_log_motion_control_helpers(application):
    cfg = WoodLogCfg(
        class_type=MultiSquareLog,
        diameter=0.2,
        length=1.0,
        num_boxes=3,
    )
    log = MultiSquareLog(cfg)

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
    wall = BrickWall(cfg)
    assert len(wall.bodies) == 6

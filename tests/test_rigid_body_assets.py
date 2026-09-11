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
        collection.get_material()  # type: ignore[call-arg]


def test_pile_spawns_clipped_positions_in_its_rotated_local_frame(application):
    cfg = PileCfg(
        object_cfg=SphereRigidBodyCfg(name="part", radius=0.1),
        num_objects=2,
        init_state=PileCfg.InitialStateCfg(
            pos=(1.0, 2.0, 3.0),
            rot=(0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)),
        ),
        sigma_pos=(10.0, 10.0, 10.0),
        position_bounds=((1.0, 1.0), (0.0, 0.0), (0.0, 0.0)),
    )

    pile = Pile(cfg)

    # Fixed local bounds clip every sample to (1, 0, 0). The pile's 90 deg Z
    # rotation maps that offset to (0, 1, 0) in world coordinates, so both
    # bodies are placed at the pile origin plus that offset: (1, 3, 3).
    assert set(pile.bodies) == {"part_000", "part_001"}
    for body in pile.bodies.values():
        assert tuple(body.getPosition()) == pytest.approx((1.0, 3.0, 3.0))


def test_pile_reset_reapplies_sampled_pose(application):
    pile = Pile(PileCfg(object_cfg=SphereRigidBodyCfg(name="part", radius=0.1)))
    body = pile.bodies["part_000"]
    body.setPosition(agx.Vec3(1.0, 2.0, 3.0))

    pile.reset()

    # The default zero position standard deviation makes every sampled pose
    # the pile origin, so reset must move the manually displaced body to zero.
    assert tuple(body.getPosition()) == pytest.approx((0.0, 0.0, 0.0))


def test_pile_applies_object_rotation_in_its_rotated_local_frame(application):
    pile = Pile(
        PileCfg(
            object_cfg=SphereRigidBodyCfg(name="part", radius=0.1),
            init_state=PileCfg.InitialStateCfg(rot=(0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5))),
            object_rot=(0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)),
        )
    )

    rotated_x_axis = pile.bodies["part_000"].getRotation() * agx.Vec3(1.0, 0.0, 0.0)
    assert tuple(rotated_x_axis) == pytest.approx((-1.0, 0.0, 0.0))


def test_pile_cfg_rejects_invalid_sampling_parameters():
    body_cfg = SphereRigidBodyCfg(name="part", radius=0.1)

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

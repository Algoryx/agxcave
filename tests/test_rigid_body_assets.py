import os
import pytest

from agxcave.agxenvs.assets.rigid_body_cfg import (
    BoxRigidBodyCfg,
    SphereRigidBodyCfg,
    CylinderRigidBodyCfg,
    CapsuleRigidBodyCfg,
    MeshRigidBodyCfg,
)
from agxcave.agxenvs.assets.openplx_cfg import OpenplxCfg
from agxcave.agxenvs.assets.openplx_rigid_body_cfg import OpenPlxRigidBodyCfg
from agxcave.agxenvs.assets.rigid_body import (
    BoxRigidBody,
    SphereRigidBody,
    CylinderRigidBody,
    CapsuleRigidBody,
    MeshRigidBody,
)
from agxcave.agxenvs.assets.openplx_rigid_body import OpenPlxRigidBody
from agxcave.agxenvs.assets.rigid_body_collection_cfg import RigidBodyCollectionCfg, RigidBodyCollection
from agxcave.agxenvs.assets.brick_wall.brick_wall import BrickWall
from agxcave.agxenvs.assets.brick_wall.brick_wall_cfg import BrickWallCfg
from agxcave.agxenvs.assets.wood_logs.log_pile_cfg import WoodLogCfg
from agxcave.agxenvs.assets.wood_logs.wood_log import MultiSquareLog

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
    assert len(asset.body.getGeometries()) == 1


def test_sphere_rigid_body_creation(application):
    cfg = SphereRigidBodyCfg(
        name="sphere",
        radius=0.1,
    )
    asset = SphereRigidBody(cfg)

    assert asset.body is not None
    assert asset.body.getName() == "sphere"
    assert len(asset.body.getGeometries()) == 1


def test_cylinder_rigid_body_creation(application):
    cfg = CylinderRigidBodyCfg(
        name="cylinder",
        radius=0.05,
        height=0.2,
    )
    asset = CylinderRigidBody(cfg)

    assert asset.body is not None
    assert asset.body.getName() == "cylinder"
    assert len(asset.body.getGeometries()) == 1


def test_capsule_rigid_body_creation(application):
    cfg = CapsuleRigidBodyCfg(
        name="capsule",
        radius=0.04,
        height=0.3,
    )
    asset = CapsuleRigidBody(cfg)

    assert asset.body is not None
    assert asset.body.getName() == "capsule"
    assert len(asset.body.getGeometries()) == 1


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
    assert len(asset.body.getGeometries()) == 1


def test_openplx_rigid_body_creation(application):
    openplx_path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "agxcave",
        "agxenvs",
        "assets",
        "wara_parts",
        "part_a_002",
        "Parts.openplx",
    )
    cfg = OpenPlxRigidBodyCfg(
        name="part",
        plx_cfg=OpenplxCfg(
            bundle_name="Parts",
            model_path=os.path.abspath(openplx_path),
            signal_interface_name="",
        ),
        plx_model_name="Parts",
        body_name="part_a_002",
    )
    asset = OpenPlxRigidBody(cfg)

    assert asset.body is not None
    assert asset.body.getName().endswith("part_a_002")
    assert len(asset.body.getGeometries()) >= 1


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
    assert collection.get_material("a") is not None
    assert collection.get_material("b") is not None

    with pytest.raises(ValueError):
        collection.get_material()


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

import pytest

from agxcave.agxenvs.assets import (
    RigidBodyCfg,
    RigidBodyCollectionCfg,
    RigidBodyGeometryCfg,
    RigidBody,
    RigidBodyCollection,
    BrickWallCfg,
    BrickWall,
)
from agxcave.agxenvs.assets.wood_logs.log_pile_cfg import WoodLogCfg
from agxcave.agxenvs.assets.wood_logs.wood_log import MultiSquareLog

try:
    import agx  # noqa: F401
except Exception as exc:  # pragma: no cover
    raise RuntimeError(
        "AGX Dynamics bindings are required for tests in test_rigid_body_assets.py. "
        "Install AGX and ensure the environment is configured."
    ) from exc


def test_rigid_body_box_creation(application):
    cfg = RigidBodyCfg(
        name="box",
        geometry=RigidBodyGeometryCfg(shape="box", size=(0.2, 0.3, 0.4)),
        init_state=RigidBodyCfg.InitialStateCfg(pos=(1.0, 2.0, 3.0)),
    )
    asset = RigidBody(cfg)

    assert asset.body is not None
    assert asset.body.getName() == "box"
    assert len(asset.body.getGeometries()) == 1


def test_rigid_body_collection_creation(application):
    a_cfg = RigidBodyCfg(
        name="a",
        geometry=RigidBodyGeometryCfg(shape="sphere", radius=0.1),
    )
    b_cfg = RigidBodyCfg(
        name="b",
        geometry=RigidBodyGeometryCfg(shape="cylinder", radius=0.05, height=0.2),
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
        wall_axis="x",
        up_axis="z",
        stagger=True,
        stagger_fraction=0.5,
    )
    wall = BrickWall(cfg)
    assert len(wall.bodies) == 6

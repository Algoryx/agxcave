"""Velocity-based reset relaxation for generic rigid body collections."""

import agx
import pytest

from agxcave.agxenvs.assets import (
    BoxRigidBodyCfg,
    CylinderRigidBodyCfg,
    RigidBodyCollection,
    RigidBodyCollectionCfg,
    SphereRigidBodyCfg,
)
from agxcave.agxenvs.relaxation_cfg import RelaxationCfg, RelaxedBodyCfg, ResetRelaxationCfg
from agxcave.agxenvs.scene import InteractiveScene, InteractiveSceneCfg
from agxcave.agxenvs.utils.cleanup import CleanupStack
from agxcave.agxenvs.utils.configclass import configclass


@pytest.fixture
def collection(sim_ctx):
    with CleanupStack() as cleanup:
        asset = RigidBodyCollection(
            RigidBodyCollectionCfg(
                name="parts",
                relaxation=RelaxationCfg(),
                rigid_bodies={
                    "box": BoxRigidBodyCfg(name="box_body", visible=False),
                    "sphere": SphereRigidBodyCfg(name="sphere_body", visible=False),
                    "cylinder": CylinderRigidBodyCfg(name="cylinder_body", visible=False),
                },
            )
        )
        cleanup.callback(asset.close)
        yield asset


@pytest.mark.parametrize("body_key", ["box", "sphere", "cylinder"])
@pytest.mark.parametrize("angular", [False, True], ids=["linear", "angular"])
def test_collection_relaxation_checks_every_body(collection, body_key, angular):
    initial = collection.reset_relaxation_status()
    assert initial.relaxed
    assert initial.name == "parts"
    assert initial.reason is None
    assert initial.metrics == {
        "box.linear_velocity": 0.0,
        "box.angular_velocity": 0.0,
        "sphere.linear_velocity": 0.0,
        "sphere.angular_velocity": 0.0,
        "cylinder.linear_velocity": 0.0,
        "cylinder.angular_velocity": 0.0,
    }

    body = collection.bodies[body_key]
    if angular:
        body.setAngularVelocity(agx.Vec3(0.1, 0.0, 0.0))
    else:
        body.setVelocity(agx.Vec3(0.1, 0.0, 0.0))

    status = collection.reset_relaxation_status()
    metric = "angular_velocity" if angular else "linear_velocity"
    assert not status.relaxed
    assert status.reason == f"velocity thresholds exceeded: {body_key}.{metric}"
    assert status.metrics is not None
    assert status.metrics[f"{body_key}.{metric}"] == pytest.approx(0.1)

    collection.reset()
    assert collection.reset_relaxation_status().relaxed


@pytest.mark.parametrize("angular", [False, True], ids=["linear", "angular"])
def test_collection_relaxation_supports_selection_and_per_body_thresholds(collection, angular):
    collection.cfg.relaxation = RelaxationCfg(
        bodies=(
            RelaxedBodyCfg(body="sphere", max_linear_velocity=0.2, max_angular_velocity=0.3),
            RelaxedBodyCfg(body="box", max_linear_velocity=0.4, max_angular_velocity=0.5),
        ),
    )
    for key in ("sphere", "box"):
        collection.bodies[key].setVelocity(agx.Vec3(0.1, 0.0, 0.0))
        collection.bodies[key].setAngularVelocity(agx.Vec3(0.0, 0.2, 0.0))
    collection.bodies["cylinder"].setVelocity(agx.Vec3(1.0, 0.0, 0.0))
    collection.bodies["cylinder"].setAngularVelocity(agx.Vec3(0.0, 1.0, 0.0))
    assert collection.reset_relaxation_status().relaxed

    for key in ("sphere", "box"):
        if angular:
            collection.bodies[key].setAngularVelocity(agx.Vec3(0.0, 0.4, 0.0))
        else:
            collection.bodies[key].setVelocity(agx.Vec3(0.3, 0.0, 0.0))
    status = collection.reset_relaxation_status()
    metric = "angular_velocity" if angular else "linear_velocity"
    assert not status.relaxed
    assert status.reason == f"velocity thresholds exceeded: sphere.{metric}"
    assert status.metrics is not None
    assert set(status.metrics) == {
        "sphere.linear_velocity",
        "sphere.angular_velocity",
        "box.linear_velocity",
        "box.angular_velocity",
    }


@pytest.mark.parametrize("body_key", ["missing", "box_body"])
def test_collection_relaxation_requires_valid_collection_keys(collection, body_key):
    collection.cfg.relaxation.bodies = (RelaxedBodyCfg(body=body_key),)
    with pytest.raises(KeyError, match=body_key):
        collection.reset_relaxation_status()


def test_empty_collection_relaxation_is_stable(sim_ctx):
    with CleanupStack() as cleanup:
        collection = RigidBodyCollection(RigidBodyCollectionCfg(relaxation=RelaxationCfg()))
        cleanup.callback(collection.close)
        status = collection.reset_relaxation_status()
        assert status.relaxed
        assert status.name == "RigidBodyCollection"
        assert status.reason is None
        assert status.metrics == {}


def test_scene_relaxation_settles_rigid_body_collection(sim_ctx):
    @configclass
    class SceneCfg(InteractiveSceneCfg):
        viewer = None
        floor = BoxRigidBodyCfg(
            size=(10.0, 10.0, 1.0),
            motion_control="static",
            visible=False,
            init_state=BoxRigidBodyCfg.InitialStateCfg(pos=(0.0, 0.0, -0.5)),
        )
        parts = RigidBodyCollectionCfg(
            relaxation=RelaxationCfg(),
            rigid_bodies={
                "low": BoxRigidBodyCfg(
                    size=(0.2, 0.2, 0.2),
                    visible=False,
                    init_state=BoxRigidBodyCfg.InitialStateCfg(pos=(-1.0, 0.0, 0.5)),
                ),
                "high": SphereRigidBodyCfg(
                    radius=0.1,
                    visible=False,
                    init_state=SphereRigidBodyCfg.InitialStateCfg(pos=(1.0, 0.0, 2.0)),
                ),
            },
        )
        reset_relaxation = ResetRelaxationCfg(max_steps=240, stable_steps=2)

    with CleanupStack() as cleanup:
        scene = InteractiveScene(SceneCfg(), sim_ctx=sim_ctx)
        cleanup.callback(scene.close)
        for _ in range(2):
            scene.reset()
            result = scene.post_reset_relaxation()
            assert result.stable
            assert result.steps > scene.cfg.reset_relaxation.stable_steps
            assert len(result.statuses) == 1
            assert result.statuses[0].name == "parts"
            assert result.statuses[0].relaxed
            for body in scene.rigid_body_collections["parts"].bodies.values():
                assert body.getPosition().z() == pytest.approx(0.1, abs=0.01)
            assert sim_ctx.sim.getTimeStamp() == 0.0

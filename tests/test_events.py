import pytest
from typing import Protocol, cast

pytest.importorskip("agx", reason="AGX Dynamics bindings are required for Franka event tests.")

from agxcave.agxenvs.assets import (
    BoxRigidBody,
    BoxRigidBodyCfg,
    RigidBodyCollection,
    RigidBodyCollectionCfg,
)
from agxcave.agxenvs.mdp import events as mdp_events
from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.managers import EventTermCfg
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.utils.cleanup import CleanupStack
from agxcave.agxtasks.manipulation.lift import mdp
from agxcave.agxtasks.manipulation.lift.config.franka.joint_position_env_cfg import FrankaCubeLiftEnvCfg


PANDA_JOINT4 = "panda_joint4"
PANDA_JOINT4_RANGE = (-1.0, -3.0)


class _EventsWithRandomizeJoints(Protocol):
    randomize_joints: EventTermCfg


def _make_cfg() -> FrankaCubeLiftEnvCfg:
    cfg = FrankaCubeLiftEnvCfg()
    cfg.sim.headless = True
    cfg.sim.render_interval = 0
    events = cast(_EventsWithRandomizeJoints, cfg.events)
    events.randomize_joints = EventTermCfg(
        func=mdp.reset_joints_from_range,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg(name="robot"),
            "position_range": {
                PANDA_JOINT4: PANDA_JOINT4_RANGE,
            },
        },
    )
    return cfg


def _panda_joint4_position(env: ManagerBasedEnv) -> float:
    robot = env.scene.articulations["robot"]
    return robot.joint_interface.position(PANDA_JOINT4)


def test_reset_joints_from_range_event_randomizes_panda_joint4_across_episodes(monkeypatch):
    # NOTE: Use below for deterministic values instead of random
    # joint4_values = iter((-1.25, -2.75, -1.25))

    # def deterministic_uniform(low: float, high: float) -> float:
    #     if (low, high) == PANDA_JOINT4_RANGE:
    #         return next(joint4_values)
    #     return (low + high) / 2.0

    # from agxcave.agxenvs.mdp import events as mdp_events
    # monkeypatch.setattr(mdp_events.random, "uniform", deterministic_uniform)

    with CleanupStack() as cleanup:
        env = ManagerBasedEnv(cfg=_make_cfg())
        cleanup.callback(env.close)
        assert env.event_manager is not None
        assert "randomize_joints" in env.event_manager.active_terms

        positions = set()
        range_low = min(PANDA_JOINT4_RANGE)
        range_high = max(PANDA_JOINT4_RANGE)
        num_episodes = 2
        for i in range(num_episodes):
            env.reset()
            position = _panda_joint4_position(env)
            assert range_low <= position <= range_high
            positions.add(position)

        # If positions are same there will be only 1
        assert len(positions) == num_episodes


def test_randomize_rigid_body_mass_sets_sampled_mass_for_single_body(application, monkeypatch):
    with CleanupStack() as cleanup:
        asset = BoxRigidBody(BoxRigidBodyCfg(name="single_body", size=(0.1, 0.1, 0.1)))
        cleanup.callback(asset.close)
        env = type("Env", (), {"scene": type("Scene", (), {"assets": {"single_body": asset}})()})()

        monkeypatch.setattr(mdp_events.random, "uniform", lambda low, high: 0.125)

        mdp_events.randomize_rigid_body_mass(
            env,
            asset_cfg=SceneEntityCfg("single_body"),
            mass_range=(0.1, 0.2),
        )

        assert asset.body.getMassProperties().getMass() == pytest.approx(0.125)


def test_randomize_rigid_body_mass_sets_sampled_mass_for_each_collection_body(application, monkeypatch):
    with CleanupStack() as cleanup:
        collection = RigidBodyCollection(
            RigidBodyCollectionCfg(
                rigid_bodies={
                    "first": BoxRigidBodyCfg(name="first", size=(0.1, 0.1, 0.1)),
                    "second": BoxRigidBodyCfg(name="second", size=(0.1, 0.1, 0.1)),
                }
            )
        )
        cleanup.callback(collection.close)
        env = type("Env", (), {"scene": type("Scene", (), {"assets": {"collection": collection}})()})()
        sampled_masses = iter((0.125, 0.175))
        monkeypatch.setattr(mdp_events.random, "uniform", lambda low, high: next(sampled_masses))

        mdp_events.randomize_rigid_body_mass(
            env,
            asset_cfg=SceneEntityCfg("collection"),
            mass_range=(0.1, 0.2),
        )

        assert [body.getMassProperties().getMass() for body in collection.bodies.values()] == pytest.approx(
            [0.125, 0.175]
        )

"""Check rock reset placement against the task's actual scaled mesh."""

import math
from types import SimpleNamespace

import pytest

pytest.importorskip("agx")

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.assets import MeshRigidBody
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.mdp.events import reset_asset_state_uniform
from agxcave.agxenvs.utils.agx_math import quat_from
from agxcave.agxenvs.utils.cleanup import CleanupStack
from agxcave.agxtasks.excavator.rock_capturing.config.rock_capturing_cfg import RockCapturingEnvCfg
from agxcave.agxtasks.excavator.rock_capturing.config.rock_capturing_easy_cfg import (
    RockCapturingEasy2EnvCfg,
    RockCapturingEasyEnvCfg,
)
from agxcave.agxtasks.excavator.rock_capturing.config.rock_capturing_vision_cfg import RockCapturingVisionEnvCfg


@pytest.mark.parametrize(
    "cfg_type",
    [RockCapturingEnvCfg, RockCapturingEasyEnvCfg, RockCapturingEasy2EnvCfg, RockCapturingVisionEnvCfg],
)
@pytest.mark.parametrize("angles", [(0.0, 0.0, 0.0), (0.3, -0.4, 1.2)])
def test_rock_reset_places_center_of_mass(application, cfg_type, angles):
    cfg = cfg_type()
    with CleanupStack() as cleanup:
        stone = MeshRigidBody(cfg.scene.stone)
        cleanup.callback(stone.close)
        env = SimpleNamespace(scene=SimpleNamespace(assets={"stone": stone}))
        event = cfg.events.reset_stone
        params = event.params | {
            "orientation_range": {axis: (angle, angle) for axis, angle in zip(("roll", "pitch", "yaw"), angles)}
        }
        rotation = quat_from(*angles)

        # Repeat after moving the body to catch offsets accumulated across resets.
        for position in [(2.0, -1.0, 3.0), (-4.0, 5.0, 2.0)]:
            stone.set_root_pose(position, (0.0, 0.0, 0.0, 1.0))
            stone.set_root_velocity((1.0, 2.0, 3.0), (4.0, 5.0, 6.0))
            event.func(env, **params)

            # No physics step: the reset itself must place the center of mass.
            assert tuple(stone.body.getCmPosition()) == pytest.approx((0.1, 4.0, 0.5))
            assert tuple(stone.body.getPosition()) != pytest.approx((0.1, 4.0, 0.5))
            actual_rotation = stone.body.getRotation()
            assert (
                actual_rotation.x(),
                actual_rotation.y(),
                actual_rotation.z(),
                actual_rotation.w(),
            ) == pytest.approx((rotation.x(), rotation.y(), rotation.z(), rotation.w()))
            assert tuple(stone.body.getVelocity()) == pytest.approx((0.0, 0.0, 0.0))
            assert tuple(stone.body.getAngularVelocity()) == pytest.approx((0.0, 0.0, 0.0))


def test_rock_root_reset_defaults_to_body_frame(application):
    with CleanupStack() as cleanup:
        stone = MeshRigidBody(RockCapturingEnvCfg().scene.stone)
        cleanup.callback(stone.close)
        env = SimpleNamespace(scene=SimpleNamespace(assets={"stone": stone}))
        reset_asset_state_uniform(
            env,
            SceneEntityCfg("stone"),
            position_range={"x": (0.1, 0.1), "y": (4.0, 4.0), "z": (0.5, 0.5)},
        )
        assert tuple(stone.body.getPosition()) == pytest.approx((0.1, 4.0, 0.5))
        assert tuple(stone.body.getCmPosition()) != pytest.approx((0.1, 4.0, 0.5))


def test_center_of_mass_reset_requires_rigid_body():
    env = SimpleNamespace(scene=SimpleNamespace(assets={"unsupported": object()}))
    with pytest.raises(TypeError, match="must be a RigidBody"):
        reset_asset_state_uniform(env, SceneEntityCfg("unsupported"), position_is_center_of_mass=True)


@pytest.fixture
def rock_env():
    cfg = RockCapturingEnvCfg()
    cfg.sim.headless = True
    cfg.sim.render_interval = 0
    cfg.scene.viewer = None
    cfg.scene.reset_relaxation.enabled = False
    env = ManagerBasedEnv(cfg)
    try:
        yield env
    finally:
        env.close()


def test_position_curricula_apply_fixed_schedules_to_reset_events(rock_env):
    env = rock_env
    manager = env.event_manager
    stone = env.scene.assets["stone"]
    initial_joints = env.cfg.events.randomize_attachment.params["position_range"].copy()

    env.reset(seed=7)
    assert stone.body.getCmPosition().y() == pytest.approx(4.0)
    joint_event = manager.get_term_cfg("randomize_attachment")
    rock_event = manager.get_term_cfg("reset_stone")
    assert joint_event.params["position_range"] == initial_joints

    for _ in range(2):
        env.total_step_count = 120_000
        env.reset(seed=7)
        ranges = joint_event.params["position_range"]
        assert ranges["boom_left_hinge_joint"] == pytest.approx((0.6, 1.015))
        assert ranges["arm_hinge_joint"] == pytest.approx((-0.7535, -1.8))
        assert ranges["bucket_rot_hinge_joint"] == (0, 0)
        assert all(math.isfinite(value) for pair in ranges.values() for value in pair)

    env.total_step_count = 225_000
    env.reset(seed=7)
    first_y = stone.body.getCmPosition().y()
    assert 3.25 <= first_y < 4.0
    for seed in (7, 11):
        env.reset(seed=seed)
        assert rock_event.params["position_range"]["y"] == pytest.approx((3.25, 5.25))
        reset_y = stone.body.getCmPosition().y()
        assert 3.25 <= reset_y <= 5.25
        if seed == 7:
            assert reset_y == pytest.approx(first_y)
        else:
            assert reset_y != pytest.approx(first_y)

    env.total_step_count = 300_000
    env.reset(seed=7)
    assert rock_event.params["position_range"]["y"] == (2.5, 6.5)
    assert env.cfg.events.reset_stone.params["position_range"]["y"] == (4, 4)
    assert env.cfg.events.randomize_attachment.params["position_range"] == initial_joints


def test_rock_capturing_resets_linked_joints_with_one_target_per_pair(rock_env, monkeypatch):
    env = rock_env
    robot = env.scene.articulations["robot"]
    set_joint_positions = robot.set_joint_positions
    targets = {}

    def record_targets(joint_positions, rebind=False):
        targets.update(joint_positions)
        set_joint_positions(joint_positions, rebind=rebind)

    monkeypatch.setattr(robot, "set_joint_positions", record_targets)
    env.total_step_count = 300_000
    env.reset(seed=15)

    names = env.cfg.events.randomize_attachment.params["position_range"]
    assert targets.keys() == names.keys() - {"boom_right_hinge_joint", "bucket_right_tilt_prismatic_joint"}
    boom = robot.joint_interface.position("boom_left_hinge_joint")
    assert 0.6 <= boom <= 1.43
    assert boom == pytest.approx(targets["boom_left_hinge_joint"], abs=0.03)
    assert robot.joint_interface.position("boom_right_hinge_joint") == pytest.approx(boom)

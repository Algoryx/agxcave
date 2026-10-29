import math
from types import SimpleNamespace
from typing import cast

import agx
import pytest
import torch

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.utils.agx_utils import transform_point_to_local, transform_vector_to_local
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator import KomatsuExcavator
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import KOMATSU_EXCAVATOR_CFG
from agxcave.agxtasks.excavator.mdp import observations, rewards, terminations


CABIN_FRAME = "Body.B1_ObserverBase"
BUCKET_FRAME = "Bucket.G_ObserverBucketEdge"


def _xyz(vector: agx.Vec3) -> tuple[float, float, float]:
    return vector.x(), vector.y(), vector.z()


def test_frame_utilities_support_world_fixed_observers():
    frame = agx.ObserverFrame("world_reference")
    frame.setLocalTransform(agx.AffineMatrix4x4(agx.Quat(math.pi / 2, agx.Vec3.Z_AXIS()), agx.Vec3(1, 2, 3)))
    point = agx.Vec3(1, 3, 3)
    vector = agx.Vec3(0, 1, 0)
    assert transform_point_to_local(point, frame) == pytest.approx((1, 0, 0), abs=1e-12)
    assert transform_vector_to_local(vector, frame) == pytest.approx((1, 0, 0), abs=1e-12)
    assert _xyz(point) == (1, 3, 3)
    assert _xyz(vector) == (0, 1, 0)
    frame.setLocalTransform(agx.AffineMatrix4x4())
    assert transform_point_to_local(point, frame) == pytest.approx((1, 3, 3))
    assert transform_vector_to_local(vector, frame) == pytest.approx((0, 1, 0))


@pytest.fixture
def robot(sim_ctx):
    cfg = KOMATSU_EXCAVATOR_CFG.copy()
    excavator = KomatsuExcavator(cfg)
    try:
        # Establish a known translated and rotated frame without stepping physics.
        body = excavator.get_rigid_body("Body")
        body.setPosition(agx.Vec3(1, 2, 3))
        body.setRotation(agx.Quat(math.pi / 2, agx.Vec3.Z_AXIS()))
        excavator.get_observer_frame(CABIN_FRAME).setLocalTransform(agx.AffineMatrix4x4())
        yield excavator
    finally:
        excavator.close()


def test_frame_utilities_transform_points_and_vectors(robot):
    point = agx.Vec3(1, 3, 3)
    vector = agx.Vec3(0, 1, 0)
    assert isinstance(transform_point_to_local(point, robot.get_observer_frame(CABIN_FRAME)), tuple)
    assert isinstance(transform_vector_to_local(vector, robot.get_observer_frame(CABIN_FRAME)), tuple)
    assert transform_point_to_local(point, robot.get_observer_frame(CABIN_FRAME)) == pytest.approx((1, 0, 0), abs=1e-12)
    assert transform_vector_to_local(vector, robot.get_observer_frame(CABIN_FRAME)) == pytest.approx(
        (1, 0, 0), abs=1e-12
    )
    assert _xyz(point) == (1, 3, 3)
    assert _xyz(vector) == (0, 1, 0)

    bucket_frame = robot.get_observer_frame(BUCKET_FRAME)
    bucket_frame.setLocalTransform(agx.AffineMatrix4x4())
    bucket = robot.get_rigid_body("Bucket")
    bucket.setPosition(agx.Vec3(4, 5, 6))
    bucket.setRotation(agx.Quat())
    assert transform_point_to_local(point, robot.get_observer_frame(BUCKET_FRAME)) == pytest.approx((-3, -2, -3))
    assert transform_vector_to_local(vector, robot.get_observer_frame(BUCKET_FRAME)) == pytest.approx((0, 1, 0))


def test_transform_callers_report_unknown_frame(robot):
    with pytest.raises(KeyError, match="missing_frame"):
        transform_point_to_local(agx.Vec3(), robot.get_observer_frame("missing_frame"))
    with pytest.raises(KeyError, match="missing_frame"):
        transform_vector_to_local(agx.Vec3(), robot.get_observer_frame("missing_frame"))


def test_excavator_observations_use_frame_utilities(robot, monkeypatch):
    tip_position = agx.Vec3(1, 3, 3)
    tip_velocity = agx.Vec3(0, 1, 0)
    monkeypatch.setattr(robot, "get_tip_position", lambda: tip_position)
    monkeypatch.setattr(robot, "get_tip_velocity", lambda: tip_velocity)
    env = cast(
        ManagerBasedEnv,
        SimpleNamespace(
            scene=SimpleNamespace(
                assets={"robot": robot, "stone": SimpleNamespace(get_position=lambda: tip_position)},
            ),
            command_manager=SimpleNamespace(get_command=lambda name: torch.tensor([1.0, 4.0, 3.0])),
            device="cpu",
        ),
    )
    expected = torch.tensor([[1.0, 0.0, 0.0]])
    torch.testing.assert_close(observations.rock_pos_rel_cabin(env), expected, atol=1e-6, rtol=0)
    torch.testing.assert_close(observations.ee_lin_pos_c(env), expected, atol=1e-6, rtol=0)
    torch.testing.assert_close(observations.ee_lin_vel_c(env), expected, atol=1e-6, rtol=0)
    torch.testing.assert_close(observations.ee_to_target_c(env), expected, atol=1e-6, rtol=0)
    torch.testing.assert_close(
        observations.target_pos_relative_to_excavator(env, target_world_pos=[1, 3, 3]),
        expected,
        atol=1e-6,
        rtol=0,
    )


def test_capture_rewards_use_bucket_frame(robot):
    frame = robot.get_observer_frame(BUCKET_FRAME)
    rock_position = frame.transformPointToWorld(agx.Vec3(0.15, 0.0, 0.3))
    env = SimpleNamespace(
        scene=SimpleNamespace(
            assets={"robot": robot, "stone": SimpleNamespace(get_position=lambda: rock_position)},
        ),
        device="cpu",
        extras={},
    )
    robot_cfg = SceneEntityCfg("robot")
    score = rewards.stone_capture_score(env, robot_cfg, SceneEntityCfg("stone"))
    assert score.shape == torch.Size([])
    assert score.item() == pytest.approx(0.5, abs=1e-6)
    rewards.rock_reach_reward(env, robot_cfg)
    assert env.extras["smooth_capture_score"] == pytest.approx(0.5, abs=1e-6)


@pytest.mark.parametrize("distance", [2.0, 5.0])
def test_cabin_distance_rewards_and_terminations(robot, sim_ctx, monkeypatch, distance):
    bucket_position = robot.get_observer_frame(CABIN_FRAME).transformPointToWorld(agx.Vec3(distance, 0, 0))
    monkeypatch.setattr(robot, "get_bucket_position", lambda: bucket_position)
    monkeypatch.setattr(robot, "get_bucket_velocity", lambda: agx.Vec3(0, 0, -2))
    monkeypatch.setattr(robot, "get_bucket_curl", lambda: 0.5)
    shovel = SimpleNamespace(getDeadLoadFraction=lambda: 0.0)
    env = SimpleNamespace(
        scene=SimpleNamespace(
            assets={"robot": robot},
            terrain=SimpleNamespace(terrain=SimpleNamespace(getShovels=lambda: [shovel])),
        ),
        device="cpu",
        extras={},
    )
    robot_cfg = SceneEntityCfg("robot")
    expected_reward = 0.0 if distance < 4.0 else 2.0 / sim_ctx.dt
    assert rewards.move_down_reward(env, robot_cfg).item() == pytest.approx(expected_reward)
    assert terminations.pullup_distance_termination(env, robot_cfg).item() == (distance < 3.0)
    shovel.getDeadLoadFraction = lambda: 0.2
    assert terminations.partially_filled_bucket_termination(
        env,
        robot_cfg,
        height_threshold=0.0,
        terminal_bucket_height_range=None,
        terminal_fill_ratio_range=None,
    ).item() == (distance < 4.0)


def test_digging_reward_uses_simulation_frame(robot, sim_ctx, monkeypatch):
    frame = robot.get_observer_frame(BUCKET_FRAME)
    velocity = frame.transformVectorToWorld(agx.Vec3(-2, 0, -0.5))
    monkeypatch.setattr(robot, "get_bucket_velocity", lambda: velocity)
    shovel = SimpleNamespace(isDigging=lambda: True)
    env = SimpleNamespace(
        sim=sim_ctx.sim,
        scene=SimpleNamespace(
            assets={"robot": robot},
            terrain=SimpleNamespace(terrain=SimpleNamespace(getShovels=lambda: [shovel])),
        ),
        device="cpu",
    )
    value = rewards.digging_direction_reward(env, SceneEntityCfg("robot"), frame_name=frame.getName())
    assert value.item() == pytest.approx(1.5 / sim_ctx.dt)
    shovel.isDigging = lambda: False
    assert rewards.digging_direction_reward(env, SceneEntityCfg("robot")).item() == 0.0

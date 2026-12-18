import math
from typing import cast

import agx
import numpy as np
import pytest

from agxcave.agxenvs.sensors import IdealIMU, IdealIMUCfg
from agxcave.agxenvs.utils.agx_math import (
    distance_2d_from_frame_to_point,
    relative_yaw_pitch_roll,
    transform_point_to_local,
    transform_point_to_world,
    transform_vector_to_local,
    transform_vector_to_world,
)
from agxcave.agxenvs.utils.cleanup import CleanupStack


@pytest.fixture
def imu_setup(simulation):
    body = agx.RigidBody()
    body.setPosition(agx.Vec3(1, 2, 3))
    body.setVelocity(agx.Vec3(4, 5, 6))
    body.setAngularVelocity(agx.Vec3(0.1, 0.2, 0.3))
    simulation.add(body)
    frame = agx.ObserverFrame("imu_frame", body, agx.AffineMatrix4x4())
    simulation.add(frame)
    with CleanupStack() as cleanup:
        imu = IdealIMU(IdealIMUCfg(attachment_frame_name="imu_frame"))
        cleanup.callback(imu.close)
        yield imu, body, frame


def test_imu_configuration_and_missing_frame(simulation):
    cfg = IdealIMUCfg(attachment_frame_name="missing_imu_frame")
    assert cfg.class_type is IdealIMU
    with pytest.raises(RuntimeError, match="missing_imu_frame"):
        cfg.class_type(cfg)


def test_imu_pose_and_motion(imu_setup):
    imu, _, frame = imu_setup
    assert isinstance(imu, IdealIMU)
    assert imu.attachment_frame == frame
    assert tuple(imu.data.position) == pytest.approx((1, 2, 3))
    assert tuple(imu.data.velocity) == pytest.approx((4, 5, 6))
    assert tuple(imu.data.local_velocity) == pytest.approx((4, 5, 6))
    assert tuple(imu.data.angular_velocity) == pytest.approx((0.1, 0.2, 0.3))
    assert tuple(imu.data.local_angular_velocity) == pytest.approx((0.1, 0.2, 0.3))
    assert distance_2d_from_frame_to_point(imu.attachment_frame, agx.Vec2(4, 6)) == pytest.approx(5)
    assert tuple(imu.data.acceleration) == pytest.approx(tuple(frame.getAcceleration()))
    assert imu.data.acceleration_magnitude == pytest.approx(frame.getAcceleration().length())


def test_imu_transforms_with_rotation(imu_setup):
    imu, body, _ = imu_setup
    body.setRotation(agx.Quat(math.pi / 2, agx.Vec3.Z_AXIS()))
    frame = imu.attachment_frame
    assert tuple(transform_point_to_local(agx.Vec3(1, 3, 3), frame)) == pytest.approx((1, 0, 0), abs=1e-12)
    assert tuple(transform_point_to_world(agx.Vec3(1, 0, 0), frame)) == pytest.approx((1, 3, 3))
    assert tuple(transform_vector_to_world(agx.Vec3(1, 0, 0), frame)) == pytest.approx((0, 1, 0), abs=1e-12)
    assert tuple(transform_vector_to_local(agx.Vec3(0, 1, 0), frame)) == pytest.approx((1, 0, 0), abs=1e-12)
    assert tuple(imu.data.local_velocity) == pytest.approx((5, -4, 6))
    assert tuple(imu.data.angular_velocity) == pytest.approx((0.1, 0.2, 0.3))
    assert tuple(imu.data.local_angular_velocity) == pytest.approx((0.2, -0.1, 0.3))
    assert imu.data.ypr == pytest.approx((math.pi / 2, 0, 0), abs=1e-12)
    assert imu.data.rpy == pytest.approx((0, 0, math.pi / 2), abs=1e-12)


def test_imu_adjustment_and_relative_orientation(imu_setup, simulation):
    imu, body, _ = imu_setup
    with CleanupStack() as cleanup:
        adjusted = IdealIMU(IdealIMUCfg(attachment_frame_name="imu_frame", euler_angle_adjustment=(0.2, 0.1, -0.3)))
        cleanup.callback(adjusted.close)
        roll_adjusted = IdealIMU(
            IdealIMUCfg(attachment_frame_name="imu_frame", euler_angle_adjustment=(0, 0, -math.pi / 2))
        )
        cleanup.callback(roll_adjusted.close)
        other_frame = agx.ObserverFrame("other_imu_frame")
        other_frame.setLocalTransform(agx.AffineMatrix4x4(agx.Quat(0.5, agx.Vec3.Z_AXIS()), agx.Vec3()))
        simulation.add(other_frame)
        other = IdealIMU(IdealIMUCfg(attachment_frame_name="other_imu_frame"))
        cleanup.callback(other.close)
        assert adjusted.data.ypr == pytest.approx((0.2, 0.1, -0.3))
        assert adjusted.data.rpy == pytest.approx((-0.3, 0.1, 0.2))
        assert roll_adjusted.data.ypr == pytest.approx((0, 0, -math.pi / 2))
        assert roll_adjusted.data.rpy == pytest.approx((-math.pi / 2, 0, 0))
        body.setRotation(agx.Quat(0.2, agx.Vec3.Z_AXIS()))
        assert relative_yaw_pitch_roll(imu.attachment_frame, other.attachment_frame) == pytest.approx(
            (0.3, 0, 0), abs=1e-12
        )


@pytest.mark.parametrize(
    ("adjustment", "expected_rpy"),
    [
        ((0.2, 0, 0), (0, 0, 0.2)),
        ((0, 0.1, 0), (0, 0.1, 0)),
        ((0, 0, -0.3), (-0.3, 0, 0)),
        ((0, 2.0, 0), (0, 2.0, 0)),
    ],
)
def test_imu_adjustment_axes(imu_setup, adjustment, expected_rpy):
    with CleanupStack() as cleanup:
        imu = IdealIMU(IdealIMUCfg(attachment_frame_name="imu_frame", euler_angle_adjustment=adjustment))
        cleanup.callback(imu.close)
        assert imu.data.ypr == pytest.approx(adjustment)
        assert imu.data.rpy == pytest.approx(expected_rpy)


def test_adjusted_orientation_is_stored_per_reading(imu_setup):
    with CleanupStack() as cleanup:
        imu = IdealIMU(IdealIMUCfg(attachment_frame_name="imu_frame", euler_angle_adjustment=(0.2, 0.1, -0.3)))
        cleanup.callback(imu.close)
        reading = imu.data
        assert reading.ypr == pytest.approx((0.2, 0.1, -0.3))
        assert reading.rpy == pytest.approx((-0.3, 0.1, 0.2))
        imu.euler_angle_adjustment = agx.Vec3(0.4, 0.0, 0.0)
        _, body, _ = imu_setup
        rotation = agx.Quat(0.3, agx.Vec3.Z_AXIS())
        body.setRotation(rotation)
        imu.update(0.01)
        assert imu.data.ypr == pytest.approx((0.7, 0.0, 0.0))
        assert reading.ypr == pytest.approx((0.2, 0.1, -0.3))
        assert reading.rpy == pytest.approx((-0.3, 0.1, 0.2))


def test_imu_data_refreshes_and_survives_reset(imu_setup):
    imu, body, frame = imu_setup
    data = imu.data.to_numpy()
    assert data.shape == (27,)
    assert data.dtype == np.float64
    np.testing.assert_allclose(data[:9], [1, 2, 3, 4, 5, 6, 4, 5, 6])
    np.testing.assert_allclose(data[15:18], tuple(frame.getAcceleration()))
    body.setPosition(agx.Vec3(7, 8, 9))
    imu.update(0.01)
    imu.reset()
    np.testing.assert_allclose(imu.data.to_numpy()[:3], [7, 8, 9])
    np.testing.assert_allclose(data[:3], [1, 2, 3])


def test_zero_period_uses_sensor_buffer_lifecycle(imu_setup):
    imu, body, _ = imu_setup
    assert tuple(imu.data.position) == pytest.approx((1, 2, 3))
    body.setPosition(agx.Vec3(7, 8, 9))
    body.setVelocity(agx.Vec3(1, 2, 3))
    assert tuple(imu.data.position) == pytest.approx((1, 2, 3))
    assert tuple(imu.data.velocity) == pytest.approx((4, 5, 6))
    imu.update(0.01)
    assert tuple(imu.data.velocity) == pytest.approx((1, 2, 3))
    assert tuple(imu.data.position) == pytest.approx((7, 8, 9))


def test_imu_period_caches_all_measurements(imu_setup):
    _, body, _ = imu_setup
    with CleanupStack() as cleanup:
        imu = IdealIMU(IdealIMUCfg(attachment_frame_name="imu_frame", update_period=0.1))
        cleanup.callback(imu.close)
        initial = imu.data.to_numpy()
        initial_local_velocity = tuple(imu.data.local_velocity)
        initial_angular_velocity = tuple(imu.data.angular_velocity)
        initial_local_angular_velocity = tuple(imu.data.local_angular_velocity)
        body.setPosition(agx.Vec3(7, 8, 9))
        body.setVelocity(agx.Vec3(1, 2, 3))
        body.setAngularVelocity(agx.Vec3(0.4, 0.5, 0.6))
        body.setRotation(agx.Quat(math.pi / 2, agx.Vec3.Z_AXIS()))
        imu.update(0.05)
        np.testing.assert_allclose(imu.data.to_numpy(), initial)
        assert tuple(imu.data.local_velocity) == pytest.approx(initial_local_velocity)
        assert tuple(imu.data.angular_velocity) == pytest.approx(initial_angular_velocity)
        assert tuple(imu.data.local_angular_velocity) == pytest.approx(initial_local_angular_velocity)
        imu.update(0.05)
        np.testing.assert_allclose(imu.data.to_numpy()[:3], [7, 8, 9])
        assert imu.data.ypr == pytest.approx((math.pi / 2, 0, 0), abs=1e-12)
        assert tuple(imu.data.local_velocity) == pytest.approx((2, -1, 3))
        assert tuple(imu.data.angular_velocity) == pytest.approx((0.4, 0.5, 0.6))
        assert tuple(imu.data.local_angular_velocity) == pytest.approx((0.5, -0.4, 0.6))
        body.setPosition(agx.Vec3(10, 11, 12))
        imu.reset()
        np.testing.assert_allclose(imu.data.to_numpy()[:3], [10, 11, 12])


def test_local_acceleration_respects_update_period(imu_setup, simulation):
    live, body, _ = imu_setup
    with CleanupStack() as cleanup:
        cached = IdealIMU(IdealIMUCfg(attachment_frame_name="imu_frame", update_period=0.1))
        cleanup.callback(cached.close)
        body.setAngularVelocity(agx.Vec3())
        body.setRotation(agx.Quat(math.pi / 2, agx.Vec3.X_AXIS()))
        simulation.stepForward()
        world = tuple(live.data.acceleration)
        assert abs(world[2]) > 0
        expected_local = (world[0], world[2], -world[1])
        assert tuple(live.data.local_acceleration) == pytest.approx(expected_local, abs=1e-10)
        assert tuple(cached.data.local_acceleration) == pytest.approx(expected_local, abs=1e-10)

        body.setRotation(agx.Quat())
        cached.update(0.05)
        assert tuple(cached.data.local_acceleration) == pytest.approx(expected_local, abs=1e-10)
        cached.update(0.05)
        live.update(0.0)
        assert tuple(cached.data.local_acceleration) == pytest.approx(tuple(live.data.acceleration), abs=1e-10)


def test_imu_observations_and_stability_use_buffered_data(imu_setup):
    from types import SimpleNamespace

    import torch

    from agxcave.agxenvs import ManagerBasedEnv
    from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
    from agxcave.agxenvs.mdp.observations import imu_pitch_from_ypr, imu_yaw_from_ypr, imu_ypr
    from agxcave.agxtasks.excavator.mdp.rewards import chassis_stability_penalty

    imu, body, _ = imu_setup
    body.setRotation(agx.Quat(0.2, agx.Vec3.Y_AXIS()))
    env = cast(ManagerBasedEnv, SimpleNamespace(scene=SimpleNamespace(sensors={"imu": imu}), device="cpu"))
    cfg = SceneEntityCfg(name="imu")

    torch.testing.assert_close(imu_ypr(env, cfg), torch.tensor([[0.0, 0.2, 0.0]]), atol=1e-6, rtol=0)
    torch.testing.assert_close(imu_pitch_from_ypr(env, cfg), torch.tensor([[0.2]]), atol=1e-6, rtol=0)
    torch.testing.assert_close(imu_yaw_from_ypr(env, cfg), torch.tensor([[0.0]]), atol=1e-6, rtol=0)
    assert chassis_stability_penalty(env, cfg).item() == pytest.approx(2.0)


def test_excavator_observations_use_cabin_frame_and_articulation_registry(imu_setup):
    from types import SimpleNamespace
    from typing import cast

    import torch

    from agxcave.agxenvs import ManagerBasedEnv
    from agxcave.agxtasks.excavator.mdp.observations import ee_lin_pos_c, ee_lin_vel_c

    _, body, frame = imu_setup
    body.setRotation(agx.Quat(math.pi / 2, agx.Vec3.Z_AXIS()))
    robot = SimpleNamespace(
        cabin_frame=frame,
        get_tip_position=lambda: agx.Vec3(1, 3, 3),
        get_tip_velocity=lambda: agx.Vec3(0, 1, 0),
    )
    env = cast(ManagerBasedEnv, SimpleNamespace(scene=SimpleNamespace(articulations={"robot": robot}), device="cpu"))
    torch.testing.assert_close(ee_lin_pos_c(env), torch.tensor([[1.0, 0.0, 0.0]]), atol=1e-6, rtol=0)
    torch.testing.assert_close(ee_lin_vel_c(env), torch.tensor([[1.0, 0.0, 0.0]]), atol=1e-6, rtol=0)

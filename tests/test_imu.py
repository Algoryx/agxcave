import math
from dataclasses import FrozenInstanceError

import agx
import numpy as np
import pytest

from agxcave.agxenvs.sensors import IdealIMU, IdealIMUCfg, IdealImuData
from agxcave.agxenvs.utils.agx_math import (
    distance_2d_from_frame_to_point,
    relative_yaw_pitch_roll,
    transform_point_to_local,
    transform_point_to_world,
    transform_vector_to_local,
    transform_vector_to_world,
)


@pytest.fixture
def imu_setup(simulation):
    body = agx.RigidBody()
    body.setPosition(agx.Vec3(1, 2, 3))
    body.setVelocity(agx.Vec3(4, 5, 6))
    body.setAngularVelocity(agx.Vec3(0.1, 0.2, 0.3))
    simulation.add(body)
    frame = agx.ObserverFrame("imu_frame", body, agx.AffineMatrix4x4())
    simulation.add(frame)
    imu = IdealIMU(IdealIMUCfg(attachment_frame_name="imu_frame"))
    try:
        yield imu, body, frame
    finally:
        imu.close()


def test_imu_configuration_and_missing_frame(simulation):
    cfg = IdealIMUCfg(attachment_frame_name="missing_imu_frame")
    assert cfg.class_type is IdealIMU
    with pytest.raises(RuntimeError, match="missing_imu_frame"):
        cfg.class_type(cfg)


def test_imu_pose_and_motion(imu_setup):
    imu, _, frame = imu_setup
    assert isinstance(imu, IdealIMU)
    assert imu.attachment_frame == frame
    assert tuple(imu.position) == pytest.approx((1, 2, 3))
    assert tuple(imu.velocity) == pytest.approx((4, 5, 6))
    assert tuple(imu.local_velocity) == pytest.approx((4, 5, 6))
    assert tuple(imu.angular_velocity) == pytest.approx((0.1, 0.2, 0.3))
    assert tuple(imu.local_angular_velocity) == pytest.approx((0.1, 0.2, 0.3))
    assert distance_2d_from_frame_to_point(imu.attachment_frame, agx.Vec2(4, 6)) == pytest.approx(5)
    assert tuple(imu.acceleration) == pytest.approx(tuple(frame.getAcceleration()))
    assert imu.acceleration_magnitude == pytest.approx(frame.getAcceleration().length())


def test_imu_transforms_with_rotation(imu_setup):
    imu, body, _ = imu_setup
    body.setRotation(agx.Quat(math.pi / 2, agx.Vec3.Z_AXIS()))
    frame = imu.attachment_frame
    assert tuple(transform_point_to_local(agx.Vec3(1, 3, 3), frame)) == pytest.approx((1, 0, 0), abs=1e-12)
    assert tuple(transform_point_to_world(agx.Vec3(1, 0, 0), frame)) == pytest.approx((1, 3, 3))
    assert tuple(transform_vector_to_world(agx.Vec3(1, 0, 0), frame)) == pytest.approx((0, 1, 0), abs=1e-12)
    assert tuple(transform_vector_to_local(agx.Vec3(0, 1, 0), frame)) == pytest.approx((1, 0, 0), abs=1e-12)
    assert tuple(imu.local_velocity) == pytest.approx((5, -4, 6))
    assert tuple(imu.angular_velocity) == pytest.approx((0.1, 0.2, 0.3))
    assert tuple(imu.local_angular_velocity) == pytest.approx((0.2, -0.1, 0.3))
    assert imu.ypr == pytest.approx((math.pi / 2, 0, 0), abs=1e-12)
    assert imu.rpy == pytest.approx((0, 0, math.pi / 2), abs=1e-12)


def test_imu_adjustment_and_relative_orientation(imu_setup, simulation):
    imu, body, _ = imu_setup
    adjusted = IdealIMU(IdealIMUCfg(attachment_frame_name="imu_frame", euler_angle_adjustment=(0.2, 0.1, -0.3)))
    roll_adjusted = IdealIMU(
        IdealIMUCfg(attachment_frame_name="imu_frame", euler_angle_adjustment=(0, 0, -math.pi / 2))
    )
    other_frame = agx.ObserverFrame("other_imu_frame")
    other_frame.setLocalTransform(agx.AffineMatrix4x4(agx.Quat(0.5, agx.Vec3.Z_AXIS()), agx.Vec3()))
    simulation.add(other_frame)
    other = IdealIMU(IdealIMUCfg(attachment_frame_name="other_imu_frame"))
    try:
        assert adjusted.ypr == pytest.approx((0.2, 0.1, -0.3))
        assert adjusted.rpy == pytest.approx((-0.3, 0.1, 0.2))
        assert roll_adjusted.ypr == pytest.approx((0, 0, -math.pi / 2))
        assert roll_adjusted.rpy == pytest.approx((-math.pi / 2, 0, 0))
        body.setRotation(agx.Quat(0.2, agx.Vec3.Z_AXIS()))
        assert relative_yaw_pitch_roll(imu.attachment_frame, other.attachment_frame) == pytest.approx(
            (0.3, 0, 0), abs=1e-12
        )
    finally:
        adjusted.close()
        roll_adjusted.close()
        other.close()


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
    imu = IdealIMU(IdealIMUCfg(attachment_frame_name="imu_frame", euler_angle_adjustment=adjustment))
    try:
        assert imu.ypr == pytest.approx(adjustment)
        assert imu.rpy == pytest.approx(expected_rpy)
    finally:
        imu.close()


def test_imu_data_refreshes_and_survives_reset(imu_setup):
    imu, body, frame = imu_setup
    data = imu.data.to_numpy()
    assert data.shape == (12,)
    assert data.dtype == np.float64
    np.testing.assert_allclose(data[:9], [1, 2, 3, 0, 0, 0, 4, 5, 6])
    np.testing.assert_allclose(data[9:], tuple(frame.getAcceleration()))
    body.setPosition(agx.Vec3(7, 8, 9))
    imu.update(0.01)
    imu.reset()
    np.testing.assert_allclose(imu.data.to_numpy()[:3], [7, 8, 9])
    np.testing.assert_allclose(data[:3], [1, 2, 3])


def test_zero_period_uses_sensor_buffer_lifecycle(imu_setup):
    imu, body, _ = imu_setup
    assert tuple(imu.position) == pytest.approx((1, 2, 3))
    body.setPosition(agx.Vec3(7, 8, 9))
    body.setVelocity(agx.Vec3(1, 2, 3))
    assert tuple(imu.position) == pytest.approx((1, 2, 3))
    assert tuple(imu.velocity) == pytest.approx((4, 5, 6))
    imu.update(0.01)
    assert tuple(imu.velocity) == pytest.approx((1, 2, 3))
    assert tuple(imu.position) == pytest.approx((7, 8, 9))


def test_imu_period_caches_all_measurements(imu_setup):
    _, body, _ = imu_setup
    imu = IdealIMU(IdealIMUCfg(attachment_frame_name="imu_frame", update_period=0.1))
    try:
        initial = imu.data.to_numpy()
        initial_local_velocity = tuple(imu.local_velocity)
        initial_angular_velocity = tuple(imu.angular_velocity)
        initial_local_angular_velocity = tuple(imu.local_angular_velocity)
        body.setPosition(agx.Vec3(7, 8, 9))
        body.setVelocity(agx.Vec3(1, 2, 3))
        body.setAngularVelocity(agx.Vec3(0.4, 0.5, 0.6))
        body.setRotation(agx.Quat(math.pi / 2, agx.Vec3.Z_AXIS()))
        imu.update(0.05)
        np.testing.assert_allclose(imu.data.to_numpy(), initial)
        assert tuple(imu.local_velocity) == pytest.approx(initial_local_velocity)
        assert tuple(imu.angular_velocity) == pytest.approx(initial_angular_velocity)
        assert tuple(imu.local_angular_velocity) == pytest.approx(initial_local_angular_velocity)
        imu.update(0.05)
        np.testing.assert_allclose(imu.data.to_numpy()[:3], [7, 8, 9])
        assert imu.ypr == pytest.approx((math.pi / 2, 0, 0), abs=1e-12)
        assert tuple(imu.local_velocity) == pytest.approx((2, -1, 3))
        assert tuple(imu.angular_velocity) == pytest.approx((0.4, 0.5, 0.6))
        assert tuple(imu.local_angular_velocity) == pytest.approx((0.5, -0.4, 0.6))
        body.setPosition(agx.Vec3(10, 11, 12))
        imu.reset()
        np.testing.assert_allclose(imu.data.to_numpy()[:3], [10, 11, 12])
    finally:
        imu.close()


def test_local_acceleration_respects_update_period(imu_setup, simulation):
    live, body, _ = imu_setup
    cached = IdealIMU(IdealIMUCfg(attachment_frame_name="imu_frame", update_period=0.1))
    try:
        body.setAngularVelocity(agx.Vec3())
        body.setRotation(agx.Quat(math.pi / 2, agx.Vec3.X_AXIS()))
        simulation.stepForward()
        world = tuple(live.acceleration)
        assert abs(world[2]) > 0
        expected_local = (world[0], world[2], -world[1])
        assert tuple(live.local_acceleration) == pytest.approx(expected_local, abs=1e-10)
        assert tuple(cached.local_acceleration) == pytest.approx(expected_local, abs=1e-10)

        body.setRotation(agx.Quat())
        cached.update(0.05)
        assert tuple(cached.local_acceleration) == pytest.approx(expected_local, abs=1e-10)
        cached.update(0.05)
        live.update(0.0)
        assert tuple(cached.local_acceleration) == pytest.approx(tuple(live.acceleration), abs=1e-10)
    finally:
        cached.close()

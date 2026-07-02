import math

import pytest

pytest.importorskip("agx", reason="AGX Dynamics bindings are required for AGX math tests.")

import agx

from agxcave.agxenvs.utils import agx_math


def _quat_is_close(actual: agx.Quat, expected: agx.Quat, tol: float = 1e-9) -> bool:
    actual_xyzw = tuple(actual)  # type: ignore
    expected_xyzw = tuple(expected)  # type: ignore
    same_sign_error = max(abs(a - e) for a, e in zip(actual_xyzw, expected_xyzw, strict=True))
    flipped_sign_error = max(abs(a + e) for a, e in zip(actual_xyzw, expected_xyzw, strict=True))
    return min(same_sign_error, flipped_sign_error) <= tol


def test_quat_from_uses_fixed_xyz_roll_pitch_yaw_convention():
    quat = agx_math.quat_from(0.0, 0.0, math.pi / 2)

    assert _quat_is_close(quat, agx.Quat(math.pi / 2, agx.Vec3.Z_AXIS()))


def test_angle_axis_error_returns_translation_and_rotation_error():
    pose = agx.AffineMatrix4x4(agx.Quat(), agx.Vec3(1.0, 2.0, 3.0))
    desired_pose = agx.AffineMatrix4x4(agx.Quat(math.pi / 2, agx.Vec3.Z_AXIS()), agx.Vec3(2.0, 4.0, 6.0))

    error = agx_math.angle_axis_error(pose, desired_pose)

    assert error == pytest.approx([1.0, 2.0, 3.0, 0.0, 0.0, math.pi / 2])


def test_angle_axis_error_wraps_rotation_to_shortest_path():
    pose = agx.AffineMatrix4x4()
    desired_pose = agx.AffineMatrix4x4(agx.Quat(3 * math.pi / 2, agx.Vec3.Z_AXIS()), agx.Vec3())

    error = agx_math.angle_axis_error(pose, desired_pose)

    assert error == pytest.approx([0.0, 0.0, 0.0, 0.0, 0.0, -math.pi / 2])


def test_quat_from_angle_axis_returns_identity_for_zero_vector():
    quat = agx_math.quat_from_angle_axis(agx.Vec3())

    assert _quat_is_close(quat, agx.Quat())


def test_angle_axis_round_trip_preserves_angle_and_axis():
    angle_axis = agx.Vec3(0.0, math.pi / 3, 0.0)

    quat = agx_math.quat_from_angle_axis(angle_axis)
    angle, axis = agx_math.angle_axis_from(quat)

    assert angle == pytest.approx(math.pi / 3)
    assert tuple(axis) == pytest.approx((0.0, 1.0, 0.0))  # type: ignore

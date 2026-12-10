from __future__ import annotations

import math

import agx
import numpy as np

AgxPose = tuple[agx.Quat, agx.Vec3]
"""AGX pose represented as ``(rotation, position)``."""

AgxTwist = tuple[agx.Vec3, agx.Vec3]
"""AGX twist represented as ``(linear_velocity, angular_velocity)``."""


def quat_from(
    roll: float,
    pitch: float,
    yaw: float,
) -> agx.Quat:
    """Return an AGX quaternion as ``(x, y, z, w)`` from roll, pitch, yaw angles.

    The input angles are applied as rotations about the fixed X, Y, and Z axes,
    which matches the common user expectation for roll, pitch, yaw.
    """
    return agx.Quat(agx.EulerAngles(roll, pitch, yaw, agx.EulerConvention.XYZs))


def angle_axis_error(
    pose: agx.AffineMatrix4x4,
    pose_d: agx.AffineMatrix4x4,
) -> np.ndarray:
    """Compute 6D pose error [position; orientation] using angle-axis orientation error."""
    x_d = np.array([*pose_d.getTranslate()])
    x = np.array([*pose.getTranslate()])
    x_err = x_d - x

    quat = agx.Quat(pose)
    quat_d = agx.Quat(pose_d)
    quat_err = quat.inverse() * quat_d

    angle_err = quat_err.getAngle()
    angle_err = (angle_err + np.pi) % (2 * np.pi) - np.pi
    axis_err = np.array([*quat_err.getUnitVector()])
    r_err = axis_err * angle_err

    return np.hstack((x_err, r_err))


def quat_from_angle_axis(angle_axis: agx.Vec3) -> agx.Quat:
    """Build a quaternion from an angle-axis vector ``axis * angle``."""
    angle = angle_axis.length()
    if math.isclose(angle, 0.0, abs_tol=1e-9):
        return agx.Quat(0.0, agx.Vec3(0, 0, 1))
    axis = angle_axis / angle
    return agx.Quat(angle, axis)


def angle_axis_from(quat: agx.Quat) -> tuple[float, agx.Vec3]:
    """Extract angle-axis representation from a quaternion."""
    angle: float = quat.getAngle()
    axis: agx.Vec3 = quat.getUnitVector()
    return angle, axis


def rotation_6d_from(rotation: agx.Quat) -> tuple[float, float, float, float, float, float]:
    """Concatenate the first two columns of the active rotation matrix.

    Order is ``[R00, R10, R20, R01, R11, R21]``: the rotated X axis followed
    by the rotated Y axis. Unit quaternions ``q`` and ``-q`` give identical
    features, including at the quaternion sign boundary around 180 degrees.
    """
    x_axis = rotation * agx.Vec3(1.0, 0.0, 0.0)
    y_axis = rotation * agx.Vec3(0.0, 1.0, 0.0)
    return x_axis.x(), x_axis.y(), x_axis.z(), y_axis.x(), y_axis.y(), y_axis.z()


def transform_point_to_local(point: agx.Vec3, frame: agx.ObserverFrame) -> agx.Vec3:
    """Return a world-space point in ``frame`` coordinates.

    Applies both translation and rotation. The frame may be attached to a
    machine or fixed in the world; the input point is left unchanged.
    """
    return frame.transformPointToLocal(point)


def transform_vector_to_local(vector: agx.Vec3, frame: agx.ObserverFrame) -> agx.Vec3:
    """Return a world-space vector in ``frame`` coordinates.

    Applies rotation only. This changes coordinates without subtracting the
    frame's velocity; the input vector is left unchanged.
    """
    return frame.transformVectorToLocal(vector)


def transform_point_to_world(point: agx.Vec3, frame: agx.ObserverFrame) -> agx.Vec3:
    """Return a point in ``frame`` as a world-space point."""
    return frame.transformPointToWorld(point)


def transform_vector_to_world(vector: agx.Vec3, frame: agx.ObserverFrame) -> agx.Vec3:
    """Return vector components in ``frame`` as a world-space vector."""
    return frame.transformVectorToWorld(vector)


def distance_2d_from_frame_to_point(frame: agx.ObserverFrame, point: agx.Vec2) -> float:
    """Return the XY-plane distance from an observer frame to a point."""
    position = frame.getPosition()
    frame_position_2d = agx.Vec2(position.x(), position.y())
    return frame_position_2d.distance(point)


def relative_yaw_pitch_roll(frame1: agx.ObserverFrame, frame2: agx.ObserverFrame) -> tuple[float, float, float]:
    """Return the relative yaw, pitch, and roll from ``frame1`` to ``frame2``."""
    quaternion1 = frame1.getRotation()
    quaternion2 = frame2.getRotation()
    quaternion_diff = quaternion2 * quaternion1.inverse()
    angles = agx.EulerAngles(quaternion_diff, agx.EulerConvention.ZYXr)
    return angles.x(), angles.y(), angles.z()

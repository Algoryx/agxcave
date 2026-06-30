from __future__ import annotations

import math
import numpy as np
import agx


AgxPose = tuple[agx.Quat, agx.Vec3]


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


def pose_to_translation_and_angle_axis_vec(
    pose: agx.AffineMatrix4x4,
) -> tuple[agx.Vec3, agx.Vec3]:
    """Extract translation and angle-axis vector (`axis * angle`) from a pose."""
    translation = pose.getTranslate()
    angle, axis = angle_axis_from(pose.getRotate())
    return translation, axis * angle

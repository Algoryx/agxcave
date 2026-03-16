from __future__ import annotations

import agx


def quat_from_rpy(
    roll: float,
    pitch: float,
    yaw: float,
) -> tuple[float, float, float, float]:
    """Return an AGX quaternion as ``(x, y, z, w)`` from roll, pitch, yaw angles.

    The input angles are applied as rotations about the fixed X, Y, and Z axes,
    which matches the common user expectation for roll, pitch, yaw.
    """
    quat = agx.Quat(agx.EulerAngles(roll, pitch, yaw, agx.EulerConvention.XYZs))
    return tuple([*quat])

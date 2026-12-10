from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import agx
import numpy as np
from agxPythonModules.agxRender.environment import simulation

from agxcave.agxenvs.utils.agx_math import transform_vector_to_local

from .sensor import Sensor

if TYPE_CHECKING:
    from .imu_cfg import IdealIMUCfg


@dataclass(frozen=True)
class IdealIMUData:
    """One reading from an IdealIMU."""

    position: agx.Vec3
    """Observer frame position in world coordinates (x, y, z), in metres."""
    velocity: agx.Vec3
    """Linear velocity along the world X, Y and Z axes, in metres per second."""
    local_velocity: agx.Vec3
    """Linear velocity along the observer frame's X, Y and Z axes, in metres per second."""
    angular_velocity: agx.Vec3
    """Angular velocity around the world X, Y and Z axes, in radians per second."""
    local_angular_velocity: agx.Vec3
    """Angular velocity around the observer frame's X, Y and Z axes, in radians per second."""
    acceleration: agx.Vec3
    """Kinematic acceleration along the world X, Y and Z axes, in m/s².

    This is AGX's acceleration without gravity compensation."""
    local_acceleration: agx.Vec3
    """Kinematic acceleration along the observer frame's X, Y and Z axes, in m/s².

    This is a coordinate transform of AGX's acceleration; it does not add
    gravity or simulate an accelerometer's specific-force reading."""
    ypr: tuple[float, float, float]
    """Adjusted world orientation as yaw, pitch, roll in radians (AGX ZYXr)."""
    rpy: tuple[float, float, float]
    """Adjusted world orientation as roll, pitch, yaw in radians (AGX XYZs)."""

    @property
    def acceleration_magnitude(self) -> float:
        """Magnitude of the kinematic acceleration in metres per second squared."""
        return self.acceleration.length()

    def to_numpy(self) -> np.ndarray:
        """Return all stored fields as a fresh float64 array of shape (27,).

        Layout, with three components each: position, velocity, local velocity,
        angular velocity, local angular velocity, acceleration, local
        acceleration, yaw/pitch/roll, and roll/pitch/yaw.
        """
        return np.array(
            [
                *self.position,
                *self.velocity,
                *self.local_velocity,
                *self.angular_velocity,
                *self.local_angular_velocity,
                *self.acceleration,
                *self.local_acceleration,
                *self.ypr,
                *self.rpy,
            ],
            dtype=np.float64,
        )


class IdealIMU(Sensor):
    """Noise-free pose and motion measurements from an observer frame.

    Measurements use the frame's position, orientation, velocity and kinematic
    acceleration. Acceleration is not an accelerometer specific-force reading;
    no gravity correction is applied. Euler adjustments are added component-wise.

    Readings are buffered and refreshed through the sensor update lifecycle.
    With a zero update period, each ``update()`` makes the buffer due for
    refresh on the next ``data`` access. Repeated accesses between updates
    return the same reading. ``update(force_recompute=True)`` refreshes it
    immediately instead.
    """

    cfg: IdealIMUCfg

    def _initialize_impl(self) -> None:
        frame = simulation().getObserverFrame(self.cfg.attachment_frame_name)
        if frame is None:
            raise RuntimeError(f"ObserverFrame {self.cfg.attachment_frame_name!r} not found in simulation.")
        self.attachment_frame: agx.ObserverFrame = frame
        self.euler_angle_adjustment = agx.Vec3(*self.cfg.euler_angle_adjustment)

    def _update_buffers_impl(self) -> None:
        frame = self.attachment_frame
        velocity = frame.getVelocity()
        angular_velocity = frame.getAngularVelocity()
        acceleration = frame.getAcceleration()
        rotation = frame.getRotation()
        adjustment = self.euler_angle_adjustment
        ypr_angles = agx.EulerAngles(rotation, agx.EulerConvention.ZYXr).asVec3() + adjustment
        rpy_angles = agx.EulerAngles(rotation, agx.EulerConvention.XYZs).asVec3() + agx.Vec3(
            adjustment.z(), adjustment.y(), adjustment.x()
        )
        ypr = agx.EulerAngles(ypr_angles, agx.EulerConvention.XYZs)
        rpy = agx.EulerAngles(rpy_angles, agx.EulerConvention.XYZs)
        self._data = IdealIMUData(
            position=frame.getPosition(),
            velocity=velocity,
            local_velocity=transform_vector_to_local(velocity, frame),
            angular_velocity=angular_velocity,
            local_angular_velocity=transform_vector_to_local(angular_velocity, frame),
            acceleration=acceleration,
            local_acceleration=transform_vector_to_local(acceleration, frame),
            ypr=(ypr.x(), ypr.y(), ypr.z()),
            rpy=(rpy.x(), rpy.y(), rpy.z()),
        )

    @property
    def data(self) -> IdealIMUData:
        """Return the current buffered IMU sample."""
        self._update_outdated_buffers()
        return self._data

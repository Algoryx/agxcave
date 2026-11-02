from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import agx
import numpy as np
from agxPythonModules.utils.environment import simulation

from agxcave.agxenvs.utils.agx_math import transform_vector_to_local

from .sensor import Sensor

if TYPE_CHECKING:
    from .imu_cfg import IdealIMUCfg


@dataclass(frozen=True)
class IdealImuData:
    """One reading from an IdealIMU."""

    position: agx.Vec3
    rotation: agx.Quat
    velocity: agx.Vec3
    local_velocity: agx.Vec3
    angular_velocity: agx.Vec3
    local_angular_velocity: agx.Vec3
    acceleration: agx.Vec3
    local_acceleration: agx.Vec3
    euler_angle_adjustment: tuple[float, float, float]

    @property
    def ypr(self) -> tuple[float, float, float]:
        """Adjusted yaw, pitch and roll in radians (AGX ZYXr convention)."""
        angle = agx.EulerAngles(self.rotation, agx.EulerConvention.ZYXr).asVec3() + agx.Vec3(
            *self.euler_angle_adjustment
        )
        ypr = agx.EulerAngles(angle, agx.EulerConvention.XYZs)
        return ypr.x(), ypr.y(), ypr.z()

    @property
    def rpy(self) -> tuple[float, float, float]:
        """Adjusted roll, pitch and yaw in radians (AGX XYZs convention)."""
        yaw_adjustment, pitch_adjustment, roll_adjustment = self.euler_angle_adjustment
        angle = agx.EulerAngles(self.rotation, agx.EulerConvention.XYZs).asVec3() + agx.Vec3(
            roll_adjustment, pitch_adjustment, yaw_adjustment
        )
        rpy = agx.EulerAngles(angle, agx.EulerConvention.XYZs)
        return rpy.x(), rpy.y(), rpy.z()

    @property
    def acceleration_magnitude(self) -> float:
        """Magnitude of the kinematic acceleration in metres per second squared."""
        return self.acceleration.length()

    def to_numpy(self) -> np.ndarray:
        """Return a fresh float64 array of shape (12,).

        Layout: world position, adjusted yaw/pitch/roll, world linear velocity,
        and world linear acceleration, each with three components.
        """
        return np.array(
            [
                *self.position,
                *self.ypr,
                *self.velocity,
                *self.acceleration,
            ],
            dtype=np.float64,
        )


class IdealIMU(Sensor):
    """Noise-free pose and motion measurements from an observer frame.

    Measurements use the frame's position, orientation, velocity and kinematic
    acceleration. Acceleration is not an accelerometer specific-force reading;
    no gravity correction is applied. Euler adjustments are added component-wise.

    Readings are buffered and refreshed through the sensor update lifecycle.
    A zero update period makes the buffer due after every sensor update.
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
        self._data = IdealImuData(
            position=frame.getPosition(),
            rotation=frame.getRotation(),
            velocity=velocity,
            local_velocity=transform_vector_to_local(velocity, frame),
            angular_velocity=angular_velocity,
            local_angular_velocity=transform_vector_to_local(angular_velocity, frame),
            acceleration=acceleration,
            local_acceleration=transform_vector_to_local(acceleration, frame),
            euler_angle_adjustment=(
                self.euler_angle_adjustment.x(),
                self.euler_angle_adjustment.y(),
                self.euler_angle_adjustment.z(),
            ),
        )

    @property
    def data(self) -> IdealImuData:
        """Return the current buffered IMU sample."""
        self._update_outdated_buffers()
        return self._data

    @property
    def position(self) -> agx.Vec3:
        """Observer frame position in world coordinates (x, y, z), in metres."""
        return self.data.position

    @property
    def ypr(self) -> tuple[float, float, float]:
        """Orientation relative to the world as adjusted (yaw, pitch, roll), in radians.

        The configured adjustment is added component-wise to AGX ZYXr angles.
        """
        return self.data.ypr

    @property
    def rpy(self) -> tuple[float, float, float]:
        """Orientation relative to the world as adjusted (roll, pitch, yaw), in radians.

        The configured adjustment is added component-wise to AGX XYZs angles.
        """
        return self.data.rpy

    @property
    def velocity(self) -> agx.Vec3:
        """Linear velocity along the world X, Y and Z axes, in metres per second."""
        return self.data.velocity

    @property
    def local_velocity(self) -> agx.Vec3:
        """Linear velocity along the observer frame's X, Y and Z axes, in metres per second."""
        return self.data.local_velocity

    @property
    def angular_velocity(self) -> agx.Vec3:
        """Angular velocity around the world X, Y and Z axes, in radians per second."""
        return self.data.angular_velocity

    @property
    def local_angular_velocity(self) -> agx.Vec3:
        """Angular velocity around the observer frame's X, Y and Z axes, in radians per second."""
        return self.data.local_angular_velocity

    @property
    def acceleration(self) -> agx.Vec3:
        """Kinematic acceleration along the world X, Y and Z axes, in m/s².

        This is AGX's acceleration without gravity compensation.
        """
        return self.data.acceleration

    @property
    def local_acceleration(self) -> agx.Vec3:
        """Kinematic acceleration along the observer frame's X, Y and Z axes, in m/s².

        This is a coordinate transform of AGX's acceleration; it does not add
        gravity or simulate an accelerometer's specific-force reading.
        """
        return self.data.local_acceleration

    @property
    def acceleration_magnitude(self) -> float:
        """Magnitude of the kinematic acceleration, in metres per second squared."""
        return self.data.acceleration_magnitude

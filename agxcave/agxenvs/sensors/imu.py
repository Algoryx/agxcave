from __future__ import annotations

from typing import TYPE_CHECKING

import agx
import numpy as np
from agxPythonModules.utils.environment import simulation

from agxcave.agxenvs.utils.agx_math import transform_vector_to_local

from .sensor import Sensor

if TYPE_CHECKING:
    from .imu_cfg import IdealIMUCfg


class IdealIMU(Sensor):
    """Noise-free pose and motion measurements from an observer frame.

    Measurements use the frame's position, orientation, velocity and kinematic
    acceleration. Acceleration is not an accelerometer specific-force reading;
    no gravity correction is applied. Euler adjustments are added component-wise.

    With a zero update period, readings are live. With a positive update period,
    readings are cached and refreshed through the sensor update lifecycle.
    """

    cfg: IdealIMUCfg

    def _initialize_impl(self) -> None:
        frame = simulation().getObserverFrame(self.cfg.attachment_frame_name)
        if frame is None:
            raise RuntimeError(f"ObserverFrame {self.cfg.attachment_frame_name!r} not found in simulation.")
        self.attachment_frame: agx.ObserverFrame = frame
        self.euler_angle_adjustment = agx.Vec3(*self.cfg.euler_angle_adjustment)

    def _update_buffers_impl(self) -> None:
        self._position = self.attachment_frame.getPosition()
        self._rotation = self.attachment_frame.getRotation()
        self._velocity = self.attachment_frame.getVelocity()
        self._local_velocity = transform_vector_to_local(self._velocity, self.attachment_frame)
        self._angular_velocity = self.attachment_frame.getAngularVelocity()
        self._local_angular_velocity = transform_vector_to_local(self._angular_velocity, self.attachment_frame)
        self._acceleration = self.attachment_frame.getAcceleration()
        self._local_acceleration = transform_vector_to_local(self._acceleration, self.attachment_frame)

    def _cached(self) -> bool:
        if self.cfg.update_period > 0.0:
            self._update_outdated_buffers()
            return True
        return False

    @property
    def data(self) -> np.ndarray:
        """Return a fresh float64 array of shape (12,).

        Layout: world position (x, y, z), adjusted yaw/pitch/roll, world linear
        velocity (x, y, z), world linear acceleration (x, y, z). Units are
        metres, radians, metres/second, and metres/second squared respectively.
        """
        position = self.position
        velocity = self.velocity
        acceleration = self.acceleration
        return np.array(
            [
                position.x(),
                position.y(),
                position.z(),
                *self.ypr,
                velocity.x(),
                velocity.y(),
                velocity.z(),
                acceleration.x(),
                acceleration.y(),
                acceleration.z(),
            ],
            dtype=np.float64,
        )

    @property
    def position(self) -> agx.Vec3:
        """Observer frame position in world coordinates (x, y, z), in metres."""
        if self._cached():
            return self._position
        return self.attachment_frame.getPosition()

    @property
    def ypr(self) -> tuple[float, float, float]:
        """Orientation relative to the world as adjusted (yaw, pitch, roll), in radians.

        The configured adjustment is added component-wise to AGX ZYXr angles.
        """
        quaternion = self._rotation if self._cached() else self.attachment_frame.getRotation()
        # adjust the yaw, pitch and roll if necessary
        angle = agx.EulerAngles(quaternion, agx.EulerConvention.ZYXr).asVec3() + self.euler_angle_adjustment
        ypr = agx.EulerAngles(angle, agx.EulerConvention.XYZs)
        return ypr.x(), ypr.y(), ypr.z()

    @property
    def rpy(self) -> tuple[float, float, float]:
        """Orientation relative to the world as adjusted (roll, pitch, yaw), in radians.

        The configured adjustment is added component-wise to AGX XYZs angles.
        """
        quaternion = self._rotation if self._cached() else self.attachment_frame.getRotation()
        # adjust the yaw, pitch and roll if necessary
        adjustment = self.euler_angle_adjustment
        angle = agx.EulerAngles(quaternion, agx.EulerConvention.XYZs).asVec3() + agx.Vec3(
            adjustment.z(), adjustment.y(), adjustment.x()
        )
        rpy = agx.EulerAngles(angle, agx.EulerConvention.XYZs)
        return rpy.x(), rpy.y(), rpy.z()

    @property
    def velocity(self) -> agx.Vec3:
        """Linear velocity along the world X, Y and Z axes, in metres per second."""
        if self._cached():
            return self._velocity
        return self.attachment_frame.getVelocity()

    @property
    def local_velocity(self) -> agx.Vec3:
        """Linear velocity along the observer frame's X, Y and Z axes, in metres per second."""
        if self._cached():
            return self._local_velocity
        return transform_vector_to_local(self.velocity, self.attachment_frame)

    @property
    def angular_velocity(self) -> agx.Vec3:
        """Angular velocity around the world X, Y and Z axes, in radians per second."""
        if self._cached():
            return self._angular_velocity
        return self.attachment_frame.getAngularVelocity()

    @property
    def local_angular_velocity(self) -> agx.Vec3:
        """Angular velocity around the observer frame's X, Y and Z axes, in radians per second."""
        if self._cached():
            return self._local_angular_velocity
        return transform_vector_to_local(self.angular_velocity, self.attachment_frame)

    @property
    def acceleration(self) -> agx.Vec3:
        """Kinematic acceleration along the world X, Y and Z axes, in m/s².

        This is AGX's acceleration without gravity compensation.
        """
        if self._cached():
            return self._acceleration
        return self.attachment_frame.getAcceleration()

    @property
    def local_acceleration(self) -> agx.Vec3:
        """Kinematic acceleration along the observer frame's X, Y and Z axes, in m/s².

        This is a coordinate transform of AGX's acceleration; it does not add
        gravity or simulate an accelerometer's specific-force reading.
        """
        if self._cached():
            return self._local_acceleration
        return transform_vector_to_local(self.acceleration, self.attachment_frame)

    @property
    def acceleration_magnitude(self) -> float:
        """Magnitude of the kinematic acceleration, in metres per second squared."""
        return self.acceleration.length()

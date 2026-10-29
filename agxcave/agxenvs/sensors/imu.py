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
    """Noise-free pose and motion measurements from an existing observer frame.

    Acceleration is AGX's world-frame kinematic acceleration, without gravity
    compensation. Euler adjustments are added to the measured angles.
    Measurements are read on demand; update and reset require no sensor state.
    """

    cfg: IdealIMUCfg

    def _initialize_impl(self) -> None:
        frame = simulation().getObserverFrame(self.cfg.attachment_frame_name)
        if frame is None:
            raise RuntimeError(f"ObserverFrame {self.cfg.attachment_frame_name!r} not found in simulation.")
        self.attachment_frame: agx.ObserverFrame = frame
        adjustment = agx.EulerAngles(*self.cfg.euler_angle_adjustment, agx.EulerConvention.ZYXr)
        quat = agx.Quat()
        adjustment.get(quat)
        self.euler_angle_adjustment = agx.EulerAngles(quat, agx.EulerConvention.ZYXr)

    def _update_buffers_impl(self) -> None:
        """No buffers are needed because measurements are read on demand."""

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
        return self.attachment_frame.getPosition()

    @property
    def ypr(self) -> tuple[float, float, float]:
        quaternion = self.attachment_frame.getRotation()
        # adjust the yaw, pitch and roll if necessary
        angle = agx.EulerAngles(quaternion, agx.EulerConvention.ZYXr).asVec3() + self.euler_angle_adjustment.asVec3()
        ypr = agx.EulerAngles(angle, agx.EulerConvention.XYZs)
        return ypr.x(), ypr.y(), ypr.z()

    @property
    def rpy(self) -> tuple[float, float, float]:
        quaternion = self.attachment_frame.getRotation()
        # adjust the yaw, pitch and roll if necessary
        adjustment = self.euler_angle_adjustment.asVec3()
        angle = agx.EulerAngles(quaternion, agx.EulerConvention.XYZs).asVec3() + agx.Vec3(
            adjustment.z(), adjustment.y(), adjustment.x()
        )
        rpy = agx.EulerAngles(angle, agx.EulerConvention.XYZs)
        return rpy.x(), rpy.y(), rpy.z()

    @property
    def velocity(self) -> agx.Vec3:
        return self.attachment_frame.getVelocity()

    @property
    def local_velocity(self) -> agx.Vec3:
        return transform_vector_to_local(self.velocity, self.attachment_frame)

    @property
    def roll_velocity(self) -> float:
        return self.attachment_frame.getAngularVelocity().x()

    @property
    def pitch_rate(self) -> float:
        return self.attachment_frame.getAngularVelocity().y()

    @property
    def acceleration(self) -> agx.Vec3:
        return self.attachment_frame.getAcceleration()

    @property
    def acceleration_magnitude(self) -> float:
        return self.acceleration.length()

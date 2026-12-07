from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import agx
import numpy as np
from agxPythonModules.agxRender.environment import simulation

from .sensor import Sensor

if TYPE_CHECKING:
    from .force_torque_sensor_cfg import IdealForceTorqueSensorCfg


@dataclass(frozen=True)
class IdealForceTorqueSensorData:
    """A lock reaction at a completed simulation time, in seconds.

    The wrench contains force XYZ in N followed by moment XYZ in N·m, about
    the observer origin and in its axes. An invalid reading has no wrench.
    """

    time: float
    wrench: np.ndarray | None = None

    @property
    def valid(self) -> bool:
        return self.wrench is not None


class IdealForceTorqueSensor(Sensor):
    """Measure the raw lock reaction on one connected body, including gravity and inertia.

    When a reading is due, sample the latest solved reaction in the current
    observer frame. Call ``update(dt)`` after stepping when used standalone.

    The lock, measured body, and observer must remain in the simulation until
    the sensor closes. The lock must remain enabled.
    """

    cfg: IdealForceTorqueSensorCfg
    _force_users: ClassVar[dict[agx.Uuid, tuple[int, bool]]] = {}
    """Map each lock UUID to its active sensor count and original force-computation setting.

    The first sensor saves the setting. The last sensor to close restores it and removes the entry.
    """

    def _initialize_impl(self) -> None:
        self._sim = simulation()
        constraint = self._sim.getLockJoint(self.cfg.constraint_name)
        if constraint is None:
            raise RuntimeError(f"LockJoint {self.cfg.constraint_name!r} not found in simulation.")
        body = self._sim.getRigidBody(self.cfg.body_name)
        if body is None:
            raise RuntimeError(f"Rigid body {self.cfg.body_name!r} not found in simulation.")
        observer = self._sim.getObserverFrame(self.cfg.reference_frame_name)
        if observer is None:
            raise RuntimeError(f"Observer frame {self.cfg.reference_frame_name!r} not found in simulation.")

        bodies = [constraint.getBodyAt(index) for index in range(constraint.getNumBodies())]
        if body not in bodies:
            raise ValueError(f"Body {self.cfg.body_name!r} is not connected to {self.cfg.constraint_name!r}.")
        self._constraint: agx.LockJoint | None = constraint
        self._body_index = bodies.index(body)
        self._observer = observer
        self._force_key = constraint.getUuid()
        users, original_setting = self._force_users.get(self._force_key, (0, constraint.getEnableComputeForces()))
        self._force_users[self._force_key] = (users + 1, original_setting)
        constraint.setEnableComputeForces(True)
        self.reset()

    def _update_buffers_impl(self) -> None:
        constraint = self._constraint
        if constraint is None or self._sim.getFrame() == self._reset_frame:
            return

        time = self._sim.getTimeStamp()
        self._sample = IdealForceTorqueSensorData(time)
        force, moment = agx.Vec3(), agx.Vec3()
        if not constraint.getLastForce(self._body_index, force, moment):
            return

        # AGX reports the reaction moment about the body's solved world anchor.
        anchor = constraint.getAttachment(self._body_index).get(agx.Attachment.ANCHOR_POS)
        offset = anchor - self._observer.getPosition()
        frame = self._observer.getFrame()
        local_force = frame.transformVectorToLocal(force)
        local_moment = frame.transformVectorToLocal(moment + offset.cross(force))
        wrench = np.array([*local_force, *local_moment], dtype=np.float64)
        if np.isfinite(wrench).all():
            wrench.setflags(write=False)
            self._sample = IdealForceTorqueSensorData(time, wrench)

    @property
    def data(self) -> IdealForceTorqueSensorData:
        self._update_outdated_buffers()
        return self._sample

    def reset(self) -> None:
        super().reset()
        # AGX retains the last reaction when the simulation clock is reset.
        self._reset_frame = self._sim.getFrame()
        self._sample = IdealForceTorqueSensorData(self._sim.getTimeStamp())

    def reset_after_relaxation(self, steps: int) -> None:
        if steps == 0:
            self.reset()
            return
        # Keep the frame recorded at scene reset so the first read can use
        # the solve from the final relaxation step.
        super().reset()

    def close(self) -> None:
        constraint = self._constraint
        if constraint is None:
            return

        users, original_setting = self._force_users[self._force_key]
        if users == 1:
            constraint.setEnableComputeForces(original_setting)
            del self._force_users[self._force_key]
        else:
            self._force_users[self._force_key] = (users - 1, original_setting)
        self._constraint = None
        self.reset()

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import agx
import numpy as np
from agxPythonModules.utils.environment import simulation

from .sensor import Sensor

if TYPE_CHECKING:
    from .force_torque_sensor_cfg import ForceTorqueSensorCfg


@dataclass(frozen=True)
class ForceTorqueSensorData:
    """A lock reaction at a completed simulation time, in seconds.

    The wrench contains force XYZ in N followed by moment XYZ in N·m, about
    the observer origin and in its axes. An invalid reading has no wrench.
    """

    time: float
    wrench: np.ndarray | None = None

    @property
    def valid(self) -> bool:
        return self.wrench is not None


class ForceTorqueSensor(Sensor):
    """Measure the raw lock reaction on one connected body, including gravity and inertia.

    When a reading is due, sample the latest solved reaction in the current
    observer frame. Call ``update(dt)`` after stepping when used standalone.
    """

    cfg: ForceTorqueSensorCfg
    # Keep force computation enabled until the last sensor on a lock closes.
    _force_users: ClassVar[dict[str, tuple[int, bool]]] = {}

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
        # Simulation lookups return borrowed handles. Own the lock until close.
        self._constraint_ref: agx.ConstraintRef | None = agx.ConstraintRef(constraint)
        self._body_index = bodies.index(body)
        self._observer = observer
        self._constraint_uuid = constraint.getUuid()
        self._force_key = str(self._constraint_uuid)
        users, original_setting = self._force_users.get(self._force_key, (0, constraint.getEnableComputeForces()))
        self._force_users[self._force_key] = (users + 1, original_setting)
        constraint.setEnableComputeForces(True)
        self.reset()

    def _update_buffers_impl(self) -> None:
        constraint = self._constraint_ref
        if constraint is None or self._sim.getFrame() == self._reset_frame:
            return

        time = self._sim.getTimeStamp()
        self._sample = ForceTorqueSensorData(time)
        if (
            not constraint.isEnabled()
            or not constraint.getValid()
            or self._sim.getConstraint(self._constraint_uuid) is None
        ):
            return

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
            self._sample = ForceTorqueSensorData(time, wrench)

    @property
    def data(self) -> ForceTorqueSensorData:
        self._update_outdated_buffers()
        return self._sample

    def reset(self) -> None:
        super().reset()
        # AGX retains the last reaction when the simulation clock is reset.
        self._reset_frame = self._sim.getFrame()
        self._sample = ForceTorqueSensorData(self._sim.getTimeStamp())

    def reset_after_relaxation(self, steps: int) -> None:
        if steps == 0:
            self.reset()
            return
        # Keep the frame recorded at scene reset so the first read can use
        # the solve from the final relaxation step.
        super().reset()

    def close(self) -> None:
        constraint = self._constraint_ref
        if constraint is None:
            return

        users, original_setting = self._force_users[self._force_key]
        if users == 1:
            constraint.setEnableComputeForces(original_setting)
            del self._force_users[self._force_key]
        else:
            self._force_users[self._force_key] = (users - 1, original_setting)
        self._constraint_ref = None
        self.reset()

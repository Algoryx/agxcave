from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import agx
import agxSDK
import numpy as np
from agxPythonModules.utils.environment import simulation

from agxcave.agxenvs.utils.deallocatable_step_event_listener import DeallocateableStepEventListener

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


class _ReactionListener(DeallocateableStepEventListener):
    def __init__(self, sensor: ForceTorqueSensor) -> None:
        super().__init__(agxSDK.StepEventListener.LAST_STEP)
        self.sensor = sensor

    def last(self, time: float) -> None:
        self.sensor._capture_reaction(time)


class ForceTorqueSensor(Sensor):
    """Measure the raw lock reaction on one connected body, including gravity and inertia.

    Capture solved reactions with their observer pose at the end of each physics
    step. The public reading follows the standard buffered sensor update period.
    """

    cfg: ForceTorqueSensorCfg
    # Keep force computation enabled until the last sensor on a lock closes.
    _force_users: ClassVar[dict[str, tuple[int, bool]]] = {}

    def _initialize_impl(self) -> None:
        self._sim: agxSDK.Simulation = simulation()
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
        self._constraint_ref = agx.ConstraintRef(constraint)
        self._body_index = bodies.index(body)
        self._observer = observer
        self.reset()

        self._listener: _ReactionListener | None = _ReactionListener(self)
        if not self._sim.add(self._listener):
            self._listener.close()
            self._listener = None
            raise RuntimeError("AGX could not add the force/torque sensor listener.")
        self._constraint_uuid = constraint.getUuid()
        self._force_key = str(self._constraint_uuid)
        users, original_setting = self._force_users.get(self._force_key, (0, constraint.getEnableComputeForces()))
        self._force_users[self._force_key] = (users + 1, original_setting)
        constraint.setEnableComputeForces(True)

    def _capture_reaction(self, time: float) -> None:
        self._latest = ForceTorqueSensorData(time)
        force, moment = agx.Vec3(), agx.Vec3()
        constraint = self._constraint_ref
        if (
            not constraint.isEnabled()
            or not constraint.getValid()
            or self._sim.getConstraint(self._constraint_uuid) is None
            or not constraint.getLastForce(self._body_index, force, moment)
        ):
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
            self._latest = ForceTorqueSensorData(time, wrench)

    def _update_buffers_impl(self) -> None:
        self._sample = self._latest

    @property
    def data(self) -> ForceTorqueSensorData:
        self._update_outdated_buffers()
        return self._sample

    def reset(self) -> None:
        super().reset()
        self._latest = self._sample = ForceTorqueSensorData(self._sim.getTimeStamp())

    def close(self) -> None:
        if self._listener is not None:
            self._sim.remove(self._listener)
            self._listener.close()
            self._listener = None
            users, original_setting = self._force_users[self._force_key]
            if users == 1:
                self._constraint_ref.setEnableComputeForces(original_setting)
                del self._force_users[self._force_key]
            else:
                self._force_users[self._force_key] = (users - 1, original_setting)
            del self._constraint_ref
            self.reset()

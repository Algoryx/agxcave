from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import agx
import agxCollide
import numpy as np
from agxPythonModules.utils.environment import simulation

from .sensor import Sensor

if TYPE_CHECKING:
    from .contact_sensor_cfg import ContactSensorCfg


class ContactSensor(Sensor):
    """Sensor reporting signed world-frame net contact forces for configured bodies.

    Bodies are resolved as ``<cfg.model_name>.<cfg.body_name>``. For each
    configured body, the sensor sums active AGX normal and tangential contact
    forces and returns one force vector per body in ``cfg.body_names`` order.
    Results are cached per simulation timestamp.
    """

    cfg: ContactSensorCfg

    def __init__(self, cfg: ContactSensorCfg) -> None:
        self._sim = None
        self._bodies: dict[str, agx.RigidBody] = {}
        self._cached_timestamp: float | None = None
        self._cached_forces: dict[str, np.ndarray] = {}
        super().__init__(cfg)

    def _initialize_impl(self) -> None:
        self._sim = simulation()
        self._bodies = {}
        for body_name in self.cfg.body_names:
            full_body_name = f"{self.cfg.model_name}.{body_name}"
            body = self._sim.getRigidBody(full_body_name)
            if body is None:
                raise RuntimeError(f"Rigid body {full_body_name!r} not found in simulation.")
            self._bodies[body_name] = body
        self.reset()

    @property
    def data(self) -> np.ndarray:
        """Net forces for all configured bodies, in configuration order."""
        return self.net_forces()

    def reset(self) -> None:
        self._cached_timestamp = None
        self._cached_forces = {}

    def net_forces(self, body_names: Sequence[str] | None = None) -> np.ndarray:
        """Return cached net signed contact forces for the requested body names."""
        self._refresh_cache()
        names = self.cfg.body_names if body_names is None else tuple(body_names)
        unknown_names = set(names).difference(self._bodies)
        if unknown_names:
            raise KeyError(f"Bodies are not configured for this contact sensor: {sorted(unknown_names)}")
        return np.stack([self._cached_forces[name] for name in names], axis=0)

    def _refresh_cache(self) -> None:
        if self._sim is None:
            raise RuntimeError("Contact sensor has not been initialized.")

        timestamp = float(self._sim.getTimeStamp())
        if self._cached_timestamp == timestamp:
            return

        self._cached_forces = {
            name: self._net_force_on_body(body)
            for name, body in self._bodies.items()
        }
        self._cached_timestamp = timestamp

    def _net_force_on_body(self, body: agx.RigidBody) -> np.ndarray:
        total_force = np.zeros(3, dtype=np.float32)
        contacts = agxCollide.GeometryContactPtrVector()
        self._sim.getSpace().getGeometryContacts(contacts, body)  # type: ignore[union-attr]

        body_name = body.getName()
        for contact in contacts:
            body0 = contact.geometry(0).getRigidBody()
            body1 = contact.geometry(1).getRigidBody()

            if body0 and body0.getName() == body_name:
                sign = 1.0
            elif body1 and body1.getName() == body_name:
                sign = -1.0
            else:
                continue

            for point in contact.points():
                normal_force = point.getNormalForce()
                tangential_force = point.getTangentialForce()
                force = np.array(normal_force.asVec3(), dtype=np.float32) + np.array(
                    tangential_force.asVec3(), dtype=np.float32
                )
                total_force += sign * force

        return total_force

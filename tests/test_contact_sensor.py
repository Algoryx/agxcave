from types import SimpleNamespace

import agx
import agxCollide
import numpy as np
import pytest

from agxcave.agxenvs.assets.articulation import Articulation
from agxcave.agxenvs.sensors import ContactSensor, ContactSensorCfg


class _TestArticulation(Articulation):
    """Minimal articulation shell backed by real AGX rigid bodies."""

    def __init__(self, bodies: dict[str, agx.RigidBody]) -> None:
        self._bodies_by_name = bodies

    def get_rigid_body(self, name: str) -> agx.RigidBody:
        return self._bodies_by_name[name]


def _add_sphere(simulation, name: str, position: tuple[float, float, float], radius: float) -> agx.RigidBody:
    body = agx.RigidBody(agxCollide.Geometry(agxCollide.Sphere(radius)))
    body.setName(name)
    body.setPosition(*position)
    simulation.add(body)
    return body


def test_contact_sensor_reports_force_for_a_contacting_articulation_body(simulation):
    ground = _add_sphere(simulation, "ground", (0.0, 0.0, 0.0), radius=0.5)
    ground.setMotionControl(agx.RigidBody.STATIC)
    foot = _add_sphere(simulation, "foot", (0.0, 0.0, 0.7), radius=0.25)

    articulation = _TestArticulation({"foot": foot})
    scene = SimpleNamespace(assets={"robot": articulation}, sim=simulation)
    sensor = ContactSensor(ContactSensorCfg(asset_name="robot", body_names=("foot",)))
    sensor.bind_scene(scene)

    for _ in range(120):
        simulation.stepForward()

    forces = sensor.net_forces()

    assert forces.shape == (1, 3)
    assert np.isfinite(forces).all()
    assert np.linalg.norm(forces[0]) > 1.0
    np.testing.assert_array_equal(sensor.data, forces)

    with pytest.raises(KeyError, match="not configured"):
        sensor.net_forces(("other_body",))

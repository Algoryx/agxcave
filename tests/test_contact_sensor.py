import agx
import agxCollide
import numpy as np
import pytest

from agxcave.agxenvs.sensors import ContactSensor, ContactSensorCfg


def _add_sphere(simulation, name: str, position: tuple[float, float, float], radius: float) -> agx.RigidBody:
    body = agx.RigidBody(agxCollide.Geometry(agxCollide.Sphere(radius)))
    body.setName(name)
    body.setPosition(*position)
    simulation.add(body)
    return body


def test_contact_sensor_reports_force_for_a_contacting_model_body(simulation):
    ground = _add_sphere(simulation, "ground", (0.0, 0.0, 0.0), radius=0.5)
    ground.setMotionControl(agx.RigidBody.STATIC)
    foot = _add_sphere(simulation, "test_robot.foot", (0.0, 0.0, 0.7), radius=0.25)

    sensor = ContactSensor(ContactSensorCfg(model_name="test_robot", body_names=("foot",)))

    for _ in range(10):
        simulation.stepForward()

    forces = sensor.net_forces()

    assert forces.shape == (1, 3)
    assert np.isfinite(forces).all()
    assert np.linalg.norm(forces[0]) > 1.0
    expected_force = np.array(agx.ContactForceReader(simulation).getContactForces(foot, ground).asVec3())
    np.testing.assert_allclose(forces[0], expected_force, rtol=1.0e-5, atol=1.0e-6)
    np.testing.assert_array_equal(sensor.data, forces)

    with pytest.raises(KeyError, match="not configured"):
        sensor.net_forces(("other_body",))


def test_contact_sensor_rejects_a_missing_configured_body(simulation):
    with pytest.raises(RuntimeError, match="Rigid body 'missing_model.foot' not found in simulation"):
        ContactSensor(ContactSensorCfg(model_name="missing_model", body_names=("foot",)))

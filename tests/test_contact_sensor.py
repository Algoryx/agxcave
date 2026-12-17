import agx
import agxCollide
import numpy as np
import pytest

from agxcave.agxenvs.sensors import ContactSensor, ContactSensorCfg
from agxcave.agxenvs.utils.cleanup import CleanupStack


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

    with CleanupStack() as cleanup:
        sensor = ContactSensor(ContactSensorCfg(model_name="test_robot", body_names=("foot",)))
        cleanup.callback(sensor.close)

        for _ in range(10):
            simulation.stepForward()
            sensor.update(simulation.getTimeStep())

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


def test_contact_sensor_reports_multiple_bodies_in_configured_order(simulation):
    left_ground = _add_sphere(simulation, "left_ground", (-2.0, 0.0, 0.0), radius=0.5)
    left_ground.setMotionControl(agx.RigidBody.STATIC)
    right_ground = _add_sphere(simulation, "right_ground", (2.0, 0.0, 0.0), radius=0.5)
    right_ground.setMotionControl(agx.RigidBody.STATIC)
    left_foot = _add_sphere(simulation, "test_robot.left_foot", (-2.0, 0.0, 0.7), radius=0.25)
    right_foot = _add_sphere(simulation, "test_robot.right_foot", (2.0, 0.0, 0.7), radius=0.25)

    with CleanupStack() as cleanup:
        sensor = ContactSensor(ContactSensorCfg(model_name="test_robot", body_names=("left_foot", "right_foot")))
        cleanup.callback(sensor.close)

        for _ in range(10):
            simulation.stepForward()
            sensor.update(simulation.getTimeStep())

        reader = agx.ContactForceReader(simulation)
        expected_forces = np.stack(
            (
                np.array(reader.getContactForces(left_foot, left_ground).asVec3()),
                np.array(reader.getContactForces(right_foot, right_ground).asVec3()),
            )
        )

        forces = sensor.net_forces()
        assert forces.shape == (2, 3)
        np.testing.assert_allclose(forces, expected_forces, rtol=1.0e-5, atol=1.0e-6)
        np.testing.assert_allclose(
            sensor.net_forces(("right_foot", "left_foot")),
            expected_forces[[1, 0]],
            rtol=1.0e-5,
            atol=1.0e-6,
        )


@pytest.mark.parametrize("period, steps_per_sample", [(0.0, 1), (0.1, 5)])
def test_contact_sensor_uses_shared_period_and_refreshes_on_reset(simulation, monkeypatch, period, steps_per_sample):
    _add_sphere(simulation, "test_robot.foot", (0.0, 0.0, 1.0), radius=0.25)
    simulation.setTimeStep(0.02)
    with CleanupStack() as cleanup:
        sensor = ContactSensor(ContactSensorCfg(model_name="test_robot", body_names=("foot",), update_period=period))
        cleanup.callback(sensor.close)
        samples = []

        def read_force(body):
            samples.append(body)
            return np.full(3, len(samples), dtype=np.float32)

        monkeypatch.setattr(sensor, "_net_force_on_body", read_force)
        np.testing.assert_array_equal(sensor.data, np.ones((1, 3), dtype=np.float32))
        expected_samples = 1
        for step in range(1, 13):
            simulation.stepForward()
            sensor.update(simulation.getTimeStep())
            expected_samples = 1 + step // steps_per_sample
            # Sampling is lazy, and both accessors share the same cached reading.
            previous_samples = len(samples)
            np.testing.assert_array_equal(sensor.net_forces(), np.full((1, 3), expected_samples))
            np.testing.assert_array_equal(sensor.data, np.full((1, 3), expected_samples))
            assert len(samples) == expected_samples
            assert len(samples) - previous_samples <= 1

        sensor.reset()
        np.testing.assert_array_equal(sensor.data, np.full((1, 3), expected_samples + 1))
        assert len(samples) == expected_samples + 1
        sensor.update(0.02)
        np.testing.assert_array_equal(sensor.data, np.full((1, 3), expected_samples + 1 + (period == 0.0)))

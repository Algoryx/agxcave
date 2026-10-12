import math

import pytest

pytest.importorskip("agx")
import agx
import agxCollide
import agxSDK

from agxcave.agxenvs.assets.articulation import reset_bodies, reset_hinge_angle_history


RESET_ANGLE = 3.0432488028414943
EQUIVALENT_NEGATIVE_ANGLE = RESET_ANGLE - 2.0 * math.pi


def _make_hinged_body_scene():
    sim = agxSDK.Simulation()
    sim.setTimeStep(0.01)

    body = agx.RigidBody(agxCollide.Geometry(agxCollide.Box(0.1, 0.1, 0.1)))
    sim.add(body)

    hinge = agx.Hinge(body, agx.Frame())
    sim.add(hinge)

    body.setRotation(agx.Quat(RESET_ANGLE, agx.Vec3.Z_AXIS()))
    reset_transform = body.getLocalTransform()

    motor = hinge.getMotor1D()
    motor.setEnable(True)
    motor.setSpeed(1.0)

    return sim, body, hinge, reset_transform


def test_reset_hinge_angle_history_refreshes_hinge_angle_before_zeroing_winding():
    sim, body, hinge, reset_transform = _make_hinged_body_scene()

    try:
        for _ in range(100):
            sim.stepForward()

        reset_bodies([body], [reset_transform])
        reset_hinge_angle_history([hinge])

        reset_angle = hinge.getAngle()
        assert reset_angle == pytest.approx(RESET_ANGLE)
        assert reset_angle != pytest.approx(EQUIVALENT_NEGATIVE_ANGLE)
    finally:
        sim.cleanup(agxSDK.Simulation.CLEANUP_ALL, False)

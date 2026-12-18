import math

import pytest

pytest.importorskip("agx")
import agx
import agxCollide
import agxSDK

from agxcave.agxenvs.assets.articulation import reset_bodies, reset_hinge_angle_history
from agxcave.agxenvs.utils.cleanup import CleanupStack


RESET_ANGLE = 3.0432488028414943
EQUIVALENT_NEGATIVE_ANGLE = RESET_ANGLE - 2.0 * math.pi


@pytest.fixture
def hinged_body_scene():
    with CleanupStack() as cleanup:
        sim = agxSDK.Simulation()
        cleanup.callback(sim.cleanup, agxSDK.Simulation.CLEANUP_ALL, False)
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

        yield sim, body, hinge, reset_transform


def test_reset_hinge_angle_history_refreshes_hinge_angle_before_zeroing_winding(hinged_body_scene):
    sim, body, hinge, reset_transform = hinged_body_scene

    for _ in range(100):
        sim.stepForward()

    reset_bodies([body], [reset_transform])
    reset_hinge_angle_history([hinge])

    reset_angle = hinge.getAngle()
    assert reset_angle == pytest.approx(RESET_ANGLE)
    assert reset_angle != pytest.approx(EQUIVALENT_NEGATIVE_ANGLE)

import os

import pytest


if "AGX_DIR" not in os.environ:
    pytest.skip(
        "AGX Dynamics environment is not sourced; set AGX_DIR before running OpenPLX integration tests.",
        allow_module_level=True,
    )

import agx
import agxPowerLine
import numpy as np

from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895 import Forwarder895
from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895_cfg import KOMATSU_FORWARDER_CFG
from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.sim.simulation_cfg import SimulationCfg
from agxcave.agxenvs.utils.cleanup import CleanupStack


# Grapple bodies that are thrown around to wind up the grapple's rotational constraints
GRAPPLE_BODY_NAMES = ("ClawOuter", "Rotator")


def _rotational_angles(robot: Forwarder895) -> dict[str, agx.RotationalAngle]:
    """The rotational angle of every 1-DOF constraint, hinges and OpenPLX ranges/actuators alike."""
    angles = {}
    for constraint in robot._constraints:
        one_dof = constraint.asConstraint1DOF()
        if one_dof is None:
            continue
        angle = agx.RotationalAngle.safeCast(one_dof.getAttachmentPair().getAngle(0))
        if angle is not None:
            angles[constraint.getName()] = angle
    return angles


def _shaft_rotations(robot: Forwarder895) -> dict[str, agx.Quat]:
    """The rotation of every powerline shaft body that is not a body of the articulation."""
    powerline = agxPowerLine.PowerLine.find(robot.sim, "OpenPlxPowerLine")
    assert powerline is not None, "The forwarder model has a powerline"
    articulation_bodies = {body.getName() for body in robot._bodies}
    rotations = {}
    for unit in powerline.getUnits():
        for i in range(unit.getNumActiveDimensions()):
            body = unit.getActiveDimension(i).getOrReserveBody()
            if body.getName() not in articulation_bodies:
                rotations[f"{unit.getName()}[{i}]"] = body.getRotation()
    return rotations


def test_forwarder_reset_restores_grapple_angle_state_after_wild_motion():
    with CleanupStack() as cleanup:
        sim_ctx = SimulationContext(
            SimulationCfg(headless=True, render_interval=0),
            agx_args=None,
        )
        cleanup.callback(sim_ctx.close)

        robot = Forwarder895(KOMATSU_FORWARDER_CFG.copy())
        cleanup.callback(robot.close)
        robot.reset()
        baseline_angles = {name: angle.getValue() for name, angle in _rotational_angles(robot).items()}
        baseline_shafts = _shaft_rotations(robot)

        # Throw the grapple around hard, as in an exploding episode, so that its constraints count whole turns and
        # the powerline shafts turn. Fixed random directions keep the test deterministic
        rng = np.random.default_rng(0)
        grapple_bodies = [robot.get_rigid_body(name) for name in GRAPPLE_BODY_NAMES]
        for _ in range(15):
            for body in grapple_bodies:
                direction = rng.normal(size=3)
                direction /= np.linalg.norm(direction)
                body.setVelocity(agx.Vec3(*(3000.0 * direction)))
                body.setAngularVelocity(agx.Vec3(*(100.0 * rng.normal(size=3))))
            robot.sim.stepForward()
        for _ in range(20):
            robot.sim.stepForward()

        assert any(angle.getWindingNumber() != 0 for angle in _rotational_angles(robot).values()), (
            "The disturbance should wind up at least one rotational constraint"
        )

        robot.reset()

        # Every rotational constraint is back at its baseline angle, with no turns carried over
        for name, angle in _rotational_angles(robot).items():
            assert angle.getWindingNumber() == 0, f"{name} kept winding number {angle.getWindingNumber()}"
            assert angle.getValue() == pytest.approx(baseline_angles[name], abs=1e-4), name

        # Every powerline shaft is back at its baseline rotation
        for name, rotation in _shaft_rotations(robot).items():
            baseline = baseline_shafts[name]
            # q and -q are the same rotation, so compare |q . baseline| with 1
            dot = sum(rotation[i] * baseline[i] for i in range(4))
            assert abs(dot) == pytest.approx(1.0, abs=1e-6), name

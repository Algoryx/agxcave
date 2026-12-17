"""Check configurable motor locking during reset relaxation with AGX motors."""

import pytest

pytest.importorskip("agx")

import agx

from agxcave.agxenvs.assets import Articulation, ArticulationCfg
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import KOMATSU_EXCAVATOR_CFG
from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895_cfg import KOMATSU_FORWARDER_CFG
from agxcave.agxenvs.utils.cleanup import CleanupStack


@pytest.mark.parametrize("enable_locking", [False, True])
@pytest.mark.parametrize("initially_locked", [False, True])
def test_articulation_relaxation_motor_locking_is_opt_in(sim_ctx, enable_locking, initially_locked):
    articulation = Articulation.__new__(Articulation)
    articulation.cfg = ArticulationCfg()
    if enable_locking:
        articulation.cfg.lock_motors_during_relaxation = True

    body = agx.RigidBody()
    hinge = agx.Hinge(body, agx.Frame())
    prismatic = agx.Prismatic(body, agx.Frame())
    articulation._constraints = [hinge, prismatic, agx.LockJoint(body, agx.Frame())]
    motors = [hinge.getMotor1D(), prismatic.getMotor1D()]
    for motor in motors:
        motor.setLockedAtZeroSpeed(initially_locked)

    articulation.prepare_reset_relaxation()
    for motor in motors:
        assert motor.getLockedAtZeroSpeed() is (enable_locking or initially_locked)

    articulation.finalize_reset_relaxation()
    for motor in motors:
        # Preserve the previous hooks' behavior: opting in ends with locking disabled.
        assert motor.getLockedAtZeroSpeed() is (initially_locked and not enable_locking)


@pytest.mark.parametrize(
    "asset_cfg",
    [KOMATSU_EXCAVATOR_CFG, KOMATSU_FORWARDER_CFG],
    ids=["excavator", "forwarder"],
)
def test_excavator_and_forwarder_use_configurable_shared_relaxation_hooks(sim_ctx, asset_cfg):
    cfg = asset_cfg.copy()
    assert cfg.lock_motors_during_relaxation is True
    cfg.plx_cfg.visible = False
    with CleanupStack() as cleanup:
        robot = cfg.class_type(cfg)
        cleanup.callback(robot.close)
        hinge = robot.joint_interface.joints["slew_hinge_joint"].constraints.main.asHinge()
        assert hinge is not None
        motor = hinge.getMotor1D()
        motor.setLockedAtZeroSpeed(False)

        robot.prepare_reset_relaxation()
        assert motor.getLockedAtZeroSpeed() is True
        robot.finalize_reset_relaxation()
        assert motor.getLockedAtZeroSpeed() is False

        # Disabling the option must also work on the concrete model classes.
        robot.cfg.lock_motors_during_relaxation = False
        motor.setLockedAtZeroSpeed(True)
        robot.prepare_reset_relaxation()
        assert motor.getLockedAtZeroSpeed() is True
        robot.finalize_reset_relaxation()
        assert motor.getLockedAtZeroSpeed() is True

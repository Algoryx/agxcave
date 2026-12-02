"""Standalone native motor configuration regressions; no model assets required."""

from typing import cast

import agx
import pytest
from agxUtil import convertSpookDampingToDampingCoefficient

from agxcave.agxenvs.control.controllers.controller_base import CommandMode
from agxcave.agxenvs.control.controllers.controller_base_cfg import JointControllerBaseCfg
from agxcave.agxenvs.control.controllers.controller_pd import (
    DelayedImplicitJointController,
    ImplicitJointController,
)
from agxcave.agxenvs.control.controllers.controller_pd_cfg import (
    DelayedImplicitJointControllerCfg,
    ImplicitJointControllerCfg,
)
from agxcave.agxenvs.control.joint import AGXConstraints, Joint, JointType


pytestmark = pytest.mark.usefixtures("joint_controller_simulation")


def native_joint(*, position=False):
    body = agx.RigidBody()
    constraint = agx.Prismatic(agx.Vec3(0, 0, 1), body)
    actuator = constraint.getLock1D() if position else constraint.getMotor1D()
    joint = Joint("slide", "slide", JointType.PRISMATIC, AGXConstraints(constraint, actuator, constraint.getRange1D()))
    # Retain the native body for the lifetime of each test.
    return body, joint


@pytest.mark.parametrize("configured", [None, False, True])
@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("delayed", [False, True])
def test_controller_preserves_native_motor_flag_unless_overridden(
    joint_controller_simulation, configured, native, delayed
):
    body, joint = native_joint()
    motor = joint.motor_actuator
    motor.setLockedAtZeroSpeed(native)
    cfg = DelayedImplicitJointControllerCfg(delay=0.2) if delayed else ImplicitJointControllerCfg()
    if configured is not None:
        cfg.locked_at_zero_speed = configured
    expected = native if configured is None else configured
    controller = cast(JointControllerBaseCfg, cfg).class_type(cfg, joint, "slide_input", CommandMode.VELOCITY)
    assert isinstance(controller, DelayedImplicitJointController if delayed else ImplicitJointController)
    assert motor.getLockedAtZeroSpeed() == expected

    for _ in range(3):
        joint_controller_simulation.setTimeStamp(0.0)
        controller.set_target(velocity=0.4)
        motor.setLockedAtZeroSpeed(not expected)
        controller.reset()
        assert motor.getLockedAtZeroSpeed() == expected
        assert controller.target.velocity == 0.0
        assert controller.compute() == 0.0
        if isinstance(controller, DelayedImplicitJointController):
            assert not controller._pending_targets
            joint_controller_simulation.setTimeStamp(1.0)
            assert controller.compute() == 0.0
            assert controller.cfg.delay == 0.2
    assert body is not None


@pytest.mark.parametrize("configured", [False, True])
def test_motor_parameters_survive_construction_and_reset(sim_ctx, configured):
    body, joint = native_joint()
    motor = joint.motor_actuator
    motor.setEnable(False)
    motor.setSpeed(0.17)
    motor.setForceRange(-12.0, 23.0)
    motor.setLocked(True)
    joint.range_limit = (-0.2, 0.3)
    cfg = ImplicitJointControllerCfg(
        locked_at_zero_speed=configured,
        stiffness=2e6,
        damping=convertSpookDampingToDampingCoefficient(0.07, 2e6),
        velocity_limits=(-0.5, 0.5),
    )
    controller = ImplicitJointController(cfg, joint, "slide_input", CommandMode.VELOCITY)
    for _ in range(3):
        assert not motor.getEnable()
        assert motor.getLocked()
        assert motor.getSpeed() == 0.17
        assert joint.effort_limit == (-12.0, 23.0)
        assert joint.range_limit == (-0.2, 0.3)
        assert motor.getStiffness() == pytest.approx(2e6)
        assert motor.getAttenuation() == pytest.approx(0.07 / sim_ctx.dt)
        assert joint.actuator_damping == pytest.approx(cfg.damping)
        assert cfg.velocity_limits == (-0.5, 0.5)
        controller.reset()
    assert body is not None


@pytest.mark.parametrize("override_config", [False, True])
def test_position_actuator_supports_default_and_explicit_false(override_config):
    body, joint = native_joint(position=True)
    joint.actuator.setEnable(True)
    joint.actuator.setPosition(0.12)
    cfg = ImplicitJointControllerCfg(locked_at_zero_speed=False) if override_config else ImplicitJointControllerCfg()
    controller = ImplicitJointController(cfg, joint, "slide_input", CommandMode.POSITION)
    controller.set_target(position=0.3)
    controller.reset()
    assert controller.target.position == joint.position
    assert joint.actuator.getEnable()
    assert joint.actuator.getPosition() == 0.12
    assert body is not None


def test_true_still_rejects_position_actuator():
    body, joint = native_joint(position=True)
    with pytest.raises(RuntimeError, match="actuator is not a Motor1D"):
        ImplicitJointController(
            ImplicitJointControllerCfg(locked_at_zero_speed=True), joint, "slide_input", CommandMode.POSITION
        )
    assert body is not None

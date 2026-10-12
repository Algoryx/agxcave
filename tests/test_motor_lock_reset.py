import agx
import pytest

from agxcave.agxenvs.assets.articulation import reset_constraints
from agxcave.agxenvs.control.controllers import (
    CommandMode,
    DelayedImplicitJointControllerCfg,
    ImplicitJointControllerCfg,
    MimicJointControllerCfg,
)
from agxcave.agxenvs.control.controllers.controller_mimic import MimicJointController
from agxcave.agxenvs.control.controllers.controller_pd import DelayedImplicitJointController, ImplicitJointController
from agxcave.agxenvs.control.joint import AGXConstraints, Joint, JointType
from agxcave.agxenvs.control.joint_interface import JointInterface


def make_joint(name, *, separate=False, position_actuator=False):
    body = agx.RigidBody()
    main = agx.Hinge(body, agx.Frame())
    actuator_constraint = agx.Prismatic(body, agx.Frame()) if separate else main
    actuator = actuator_constraint.getLock1D() if position_actuator else actuator_constraint.getMotor1D()
    joint = Joint(name, name, JointType.HINGE, AGXConstraints(main, actuator, main.getRange1D()))
    return joint, body, actuator_constraint


def make_interface(joints, controllers):
    interface = JointInterface.__new__(JointInterface)
    interface._actuated_joints = {joint.name: joint for joint in joints}
    interface._controllers = controllers
    return interface


@pytest.mark.parametrize("separate", [False, True])
@pytest.mark.parametrize("locked", [False, True])
@pytest.mark.parametrize("delayed", [False, True])
def test_interface_reset_clears_motor_reference_and_restores_config(separate, locked, delayed):
    joint, body, actuator_constraint = make_joint("joint", separate=separate)
    if delayed:
        cfg = DelayedImplicitJointControllerCfg(locked_at_zero_speed=locked, min_delay=2, max_delay=2)
        controller = DelayedImplicitJointController(cfg, joint, "input", CommandMode.VELOCITY)
    else:
        cfg = ImplicitJointControllerCfg(locked_at_zero_speed=locked)
        controller = ImplicitJointController(cfg, joint, "input", CommandMode.VELOCITY)
    interface = make_interface([joint], {joint.name: controller})
    for _ in range(3):
        controller.set_target(velocity=1.0)
        joint.motor_actuator.setLockedAtZeroSpeed(not locked)
        joint.motor_actuator.setLocked(True)
        interface.reset()
        assert joint.motor_actuator.getLocked() is False
        assert joint.actuator_locked_at_zero_speed is locked
        assert controller.target.velocity == 0.0
        assert controller.compute() == 0.0
        if separate:
            assert joint.constraints.main.getMotor1D().getLockedAtZeroSpeed() is False


@pytest.mark.parametrize("locked", [False, True])
def test_interface_reset_restores_mimic_motor_after_source(locked):
    source_joint, source_body, source_constraint = make_joint("source", separate=True)
    mimic_joint, mimic_body, mimic_constraint = make_joint("mimic", separate=True)
    source_cfg = ImplicitJointControllerCfg(locked_at_zero_speed=locked)
    source = ImplicitJointController(source_cfg, source_joint, "source_input", CommandMode.VELOCITY)
    mimic = MimicJointController(MimicJointControllerCfg(mimic="source"), mimic_joint, "mimic_input", source)
    # Joint iteration may encounter the mimic first; all locks are cleared
    # before the controllers are reset in their builder's dependency order.
    interface = make_interface([mimic_joint, source_joint], {"source": source, "mimic": mimic})
    for joint in (source_joint, mimic_joint):
        joint.motor_actuator.setLockedAtZeroSpeed(not locked)
        joint.motor_actuator.setLocked(True)
    source.set_target(velocity=1.0)
    interface.reset()
    for joint in (source_joint, mimic_joint):
        assert joint.motor_actuator.getLocked() is False
        assert joint.actuator_locked_at_zero_speed is locked
    assert mimic.compute() == 0.0


def test_interface_reset_preserves_position_actuator_settings():
    joint, body, constraint = make_joint("joint", position_actuator=True)
    joint.actuator.setPosition(0.75)
    joint.actuator.setEnable(True)
    interface = make_interface([joint], {})
    interface.reset()
    assert joint.actuator.getPosition() == 0.75
    assert joint.actuator.getEnable() is True


def test_joint_without_actuator_can_reset_motor_lock():
    joint, body, constraint = make_joint("joint")
    joint.constraints.actuator = None
    joint.reset_motor_lock()


@pytest.mark.parametrize("constraint_type", [agx.Hinge, agx.Prismatic])
def test_constraint_reset_clears_explicit_and_zero_speed_locks(constraint_type):
    body = agx.RigidBody()
    constraint = constraint_type(body, agx.Frame())
    motor = constraint.getMotor1D()
    motor.setLockedAtZeroSpeed(True)
    motor.setLocked(True)
    reset_constraints([constraint])
    assert motor.getLocked() is False
    assert motor.getLockedAtZeroSpeed() is False

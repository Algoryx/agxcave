import agx
import pytest

from agxcave.agxenvs.control.controllers import (
    CommandMode,
    DelayedImplicitJointControllerCfg,
    ImplicitJointControllerCfg,
    MimicJointControllerCfg,
)
from agxcave.agxenvs.control.controllers.controller_mimic import MimicJointController
from agxcave.agxenvs.control.controllers.controller_pd import (
    DelayedImplicitJointController,
    IdealPDJointController,
    ImplicitJointController,
)
from agxcave.agxenvs.control.controllers.controller_pd_cfg import IdealPDJointControllerCfg
from agxcave.agxenvs.control.joint import AGXConstraints, Joint, JointType


def make_joint(name: str) -> Joint:
    hinge = agx.Hinge()
    return Joint(
        name=name,
        group_name=name,
        kind=JointType.HINGE,
        constraints=AGXConstraints(
            main=hinge,
            actuator=hinge.getMotor1D(),
            range=hinge.getRange1D(),
        ),
    )


def test_ideal_pd_controller_exposes_cfg_and_reads_gains():
    cfg = IdealPDJointControllerCfg(stiffness=10.0, damping=2.0)

    controller = IdealPDJointController(cfg, make_joint("joint"), "joint_input", CommandMode.POSITION)

    assert controller.cfg is cfg
    assert controller.stiffness == 10.0
    assert controller.damping == 2.0


def test_ideal_pd_controller_defaults_missing_gains_to_zero():
    controller = IdealPDJointController(
        IdealPDJointControllerCfg(), make_joint("joint"), "joint_input", CommandMode.POSITION
    )

    assert controller.stiffness == 0.0
    assert controller.damping == 0.0


def test_implicit_controller_exposes_cfg():
    cfg = ImplicitJointControllerCfg(stiffness=10.0, velocity_limit=1.0)

    controller = ImplicitJointController(cfg, make_joint("joint"), "joint_input", CommandMode.VELOCITY)

    assert controller.cfg is cfg
    assert controller.cfg.velocity_limit == 1.0


def test_delayed_implicit_controller_exposes_cfg():
    cfg = DelayedImplicitJointControllerCfg(delay=2)

    controller = DelayedImplicitJointController(cfg, make_joint("joint"), "joint_input", CommandMode.VELOCITY)

    assert controller.cfg is cfg
    assert controller.cfg.delay == 2


@pytest.mark.parametrize("delay", [0, 1, 3])
@pytest.mark.parametrize(
    ("command_mode", "target_field"),
    [(CommandMode.POSITION, "position"), (CommandMode.VELOCITY, "velocity"), (CommandMode.EFFORT, "effort")],
)
def test_delayed_implicit_controller_uses_fixed_delay_after_creation_and_reset(delay, command_mode, target_field):
    controller = DelayedImplicitJointController(
        DelayedImplicitJointControllerCfg(delay=delay), make_joint("joint"), "joint_input", command_mode
    )

    for _ in range(3):
        assert controller.compute() == pytest.approx(0.0)
        commands = [float(step) for step in range(1, 2 * delay + 5)]
        expected_outputs = ([0.0] * delay + commands)[: len(commands)]
        for command, expected in zip(commands, expected_outputs, strict=True):
            controller.set_target(**{target_field: command})
            assert controller.compute() == pytest.approx(expected)
            # Reading the output must not advance the delay buffer.
            assert controller.compute() == pytest.approx(expected)
        controller.reset()


def test_delayed_implicit_controller_defaults_to_zero_delay():
    cfg = DelayedImplicitJointControllerCfg()
    cfg.validate()
    assert cfg.delay == 0


def test_delayed_implicit_controller_rejects_negative_delay():
    cfg = DelayedImplicitJointControllerCfg(delay=-1)
    with pytest.raises(ValueError, match="delay must be non-negative"):
        cfg.validate()


@pytest.mark.parametrize(
    ("cfg", "field"),
    [
        (ImplicitJointControllerCfg(velocity_limit=-1.0), "velocity_limit"),
        (ImplicitJointControllerCfg(velocity_limit_stiffness=-1.0), "velocity_limit_stiffness"),
        (DelayedImplicitJointControllerCfg(velocity_limit=-1.0), "velocity_limit"),
        (DelayedImplicitJointControllerCfg(velocity_limit_stiffness=-1.0), "velocity_limit_stiffness"),
        (DelayedImplicitJointControllerCfg(delay=-1), "delay"),
    ],
)
def test_implicit_controller_validates_config_before_configuring_joint(cfg: ImplicitJointControllerCfg, field: str):
    joint = make_joint("joint")
    initial_stiffness = joint.actuator_stiffness
    cfg.stiffness = 42.0

    with pytest.raises(ValueError, match=field):
        cfg.class_type(cfg, joint, "joint_input", CommandMode.VELOCITY)

    assert joint.actuator_stiffness == initial_stiffness


def test_mimic_controller_exposes_cfg_and_mirrors_source():
    source = IdealPDJointController(
        IdealPDJointControllerCfg(stiffness=2.0), make_joint("source"), "source_input", CommandMode.POSITION
    )
    source.set_target(position=source.joint.position + 0.5)
    cfg = MimicJointControllerCfg(mimic="source", control_sign=-1.0)

    controller = MimicJointController(cfg, make_joint("mimic"), "mimic_input", source)

    assert controller.cfg is cfg
    assert controller.compute() == pytest.approx(-source.compute())

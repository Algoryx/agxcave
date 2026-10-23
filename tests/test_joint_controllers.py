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
    cfg = DelayedImplicitJointControllerCfg(min_delay=1, max_delay=2)

    controller = DelayedImplicitJointController(cfg, make_joint("joint"), "joint_input", CommandMode.VELOCITY)

    assert controller.cfg is cfg
    assert controller.cfg.max_delay == 2


def test_mimic_controller_exposes_cfg_and_mirrors_source():
    source = IdealPDJointController(
        IdealPDJointControllerCfg(stiffness=2.0), make_joint("source"), "source_input", CommandMode.POSITION
    )
    source.set_target(position=source.joint.position + 0.5)
    cfg = MimicJointControllerCfg(mimic="source", control_sign=-1.0)

    controller = MimicJointController(cfg, make_joint("mimic"), "mimic_input", source)

    assert controller.cfg is cfg
    assert controller.compute() == pytest.approx(-source.compute())

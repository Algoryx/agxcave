import agx
import pytest
from agxPythonModules.agxRender.environment import simulation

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
from agxcave.agxenvs.utils.configclass import MISSING


pytestmark = pytest.mark.usefixtures("joint_controller_simulation")


def make_joint(name: str) -> Joint:
    sim = simulation()
    body = agx.RigidBody()
    hinge = agx.Hinge(body, agx.Frame())
    sim.add(body)
    sim.add(hinge)
    assert hinge.getValid()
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
    cfg = ImplicitJointControllerCfg(stiffness=10.0, velocity_limits=(-1.0, 1.0))

    controller = ImplicitJointController(cfg, make_joint("joint"), "joint_input", CommandMode.VELOCITY)

    assert controller.cfg is cfg
    assert controller.cfg.velocity_limits == (-1.0, 1.0)


@pytest.mark.parametrize("cfg_type", [ImplicitJointControllerCfg, DelayedImplicitJointControllerCfg])
@pytest.mark.parametrize("field", ["velocity_deadband", "effort_deadband", "velocity_limits"])
def test_implicit_controller_validates_config_after_overrides(cfg_type, field):
    cfg = cfg_type()
    cfg.from_dict({field: (0.1, 0.2)})
    joint = make_joint("joint")
    stiffness = joint.actuator_stiffness
    cfg.stiffness = 123.0

    with pytest.raises(ValueError, match=field):
        cfg.class_type(cfg, joint, "joint_input", CommandMode.VELOCITY)

    assert joint.actuator_stiffness == stiffness


@pytest.mark.parametrize("cfg_type", [ImplicitJointControllerCfg, DelayedImplicitJointControllerCfg])
def test_implicit_config_can_be_corrected_before_validation(cfg_type):
    cfg = cfg_type(velocity_limits=(0.1, 0.2))
    cfg.velocity_limits = (-0.1, 0.2)
    cfg.validate()
    controller = cfg.class_type(cfg, make_joint("joint"), "joint_input", CommandMode.VELOCITY)
    assert controller.cfg is cfg


def test_ideal_pd_controller_validates_required_config_fields():
    cfg = IdealPDJointControllerCfg(class_type=MISSING)
    with pytest.raises(TypeError, match="class_type"):
        IdealPDJointController(cfg, make_joint("joint"), "joint_input", CommandMode.POSITION)


def test_delayed_implicit_controller_exposes_cfg():
    cfg = DelayedImplicitJointControllerCfg(delay=0.2)

    controller = DelayedImplicitJointController(cfg, make_joint("joint"), "joint_input", CommandMode.VELOCITY)

    assert controller.cfg is cfg
    assert controller.cfg.delay == 0.2


@pytest.mark.parametrize("delay", [0.0, 0.1, 0.3])
@pytest.mark.parametrize(
    ("command_mode", "target_field"),
    [(CommandMode.POSITION, "position"), (CommandMode.VELOCITY, "velocity"), (CommandMode.EFFORT, "effort")],
)
def test_delayed_implicit_controller_uses_duration_after_creation_and_reset(
    joint_controller_simulation, delay, command_mode, target_field
):
    controller = DelayedImplicitJointController(
        DelayedImplicitJointControllerCfg(delay=delay), make_joint("joint"), "joint_input", command_mode
    )

    for _ in range(3):
        joint_controller_simulation.setTimeStamp(0.0)
        assert controller.compute() == pytest.approx(0.0)
        for step in range(1, 12):
            timestamp = step * 0.1
            joint_controller_simulation.setTimeStamp(timestamp)
            controller.set_target(**{target_field: float(step)})
            expected = max(0.0, step - round(delay / 0.1))
            joint_controller_simulation.setTimeStamp(timestamp)
            assert controller.compute() == pytest.approx(expected)
            # Reading the output must not advance pending commands.
            assert controller.compute() == pytest.approx(expected)
        controller.reset()


def test_delayed_implicit_controller_defaults_to_zero_delay():
    cfg = DelayedImplicitJointControllerCfg()
    cfg.validate()
    assert cfg.delay == 0.0


@pytest.mark.parametrize("delay", [-1.0, float("nan"), float("inf"), -float("inf")])
def test_delayed_implicit_controller_rejects_invalid_delay(delay):
    cfg = DelayedImplicitJointControllerCfg(delay=delay)
    with pytest.raises(ValueError, match="delay must be non-negative"):
        cfg.validate()


@pytest.mark.parametrize(
    ("cfg", "field"),
    [
        (ImplicitJointControllerCfg(velocity_limits=(1.0, None)), "velocity_limits"),
        (ImplicitJointControllerCfg(velocity_limit_stiffness=-1.0), "velocity_limit_stiffness"),
        (DelayedImplicitJointControllerCfg(velocity_limits=(1.0, None)), "velocity_limits"),
        (DelayedImplicitJointControllerCfg(velocity_limit_stiffness=-1.0), "velocity_limit_stiffness"),
        (DelayedImplicitJointControllerCfg(delay=-1), "delay"),
        (DelayedImplicitJointControllerCfg(delay=float("nan")), "delay"),
        (DelayedImplicitJointControllerCfg(delay=float("inf")), "delay"),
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


@pytest.mark.parametrize("mode", [CommandMode.VELOCITY, CommandMode.EFFORT])
@pytest.mark.parametrize("command", [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3])
def test_implicit_deadband_filters_in_joint_coordinates(mode, command):
    joint = make_joint("joint")
    joint.affine.scale = -2.0
    joint.control_sign = -1.0
    cfg = ImplicitJointControllerCfg(velocity_deadband=(-0.2, 0.2), effort_deadband=(-0.2, 0.2))
    controller = ImplicitJointController(cfg, joint, "joint_input", mode)
    if mode == CommandMode.VELOCITY:
        controller.set_target(velocity=command)
        expected = command / 2.0
    else:
        controller.set_target(effort=command)
        expected = -command

    assert controller.compute() == pytest.approx(0.0 if abs(command) <= 0.2 else expected)
    assert controller.compute() == pytest.approx(0.0 if abs(command) <= 0.2 else expected)
    if mode == CommandMode.VELOCITY:
        assert controller.target.velocity == command
    else:
        assert controller.target.effort == command


@pytest.mark.parametrize("mode", [CommandMode.VELOCITY, CommandMode.EFFORT])
def test_implicit_deadband_disabled_by_default(mode):
    controller = ImplicitJointController(ImplicitJointControllerCfg(), make_joint("joint"), "joint_input", mode)
    if mode == CommandMode.VELOCITY:
        controller.set_target(velocity=1e-8)
    else:
        controller.set_target(effort=1e-8)
    assert controller.compute() == pytest.approx(1e-8)


@pytest.mark.parametrize("cfg_type", [ImplicitJointControllerCfg, DelayedImplicitJointControllerCfg])
@pytest.mark.parametrize("field", ["velocity_deadband", "effort_deadband"])
@pytest.mark.parametrize(
    "value",
    [(value, 0.0) for value in (float("inf"), -float("inf"), float("nan"))]
    + [(0.0, value) for value in (float("inf"), -float("inf"), float("nan"))],
)
def test_deadband_validation_rejects_nonfinite_bounds(cfg_type, field, value):
    with pytest.raises(ValueError, match=field):
        cfg_type(**{field: value}).validate()


@pytest.mark.parametrize("command", [-0.3, 0.3])
def test_velocity_limit_preserves_requested_target_with_deadband_disabled(command):
    cfg = ImplicitJointControllerCfg(velocity_limits=(-0.1, 0.1))
    controller = ImplicitJointController(cfg, make_joint("joint"), "joint_input", CommandMode.VELOCITY)
    controller.set_target(velocity=command)

    assert controller.compute() == pytest.approx(command / 3.0)
    assert controller.target.velocity == command

    cfg.velocity_limits = (-0.4, 0.4)
    assert controller.compute() == pytest.approx(command)
    assert controller.target.velocity == command


def test_velocity_deadband_precedes_limit_and_preserves_target():
    cfg = ImplicitJointControllerCfg(velocity_deadband=(-0.2, 0.2), velocity_limits=(-0.1, 0.1))
    controller = ImplicitJointController(cfg, make_joint("joint"), "joint_input", CommandMode.VELOCITY)
    controller.set_target(velocity=0.3)
    assert controller.compute() == pytest.approx(0.1)
    assert controller.target.velocity == 0.3
    controller.set_target(velocity=0.15)
    assert controller.compute() == 0.0
    assert controller.target.velocity == 0.15


@pytest.mark.parametrize("mode", [CommandMode.VELOCITY, CommandMode.EFFORT])
def test_delayed_deadband_filters_effective_target_and_mimic(joint_controller_simulation, mode):
    cfg = DelayedImplicitJointControllerCfg(velocity_deadband=(-0.2, 0.2), effort_deadband=(-0.2, 0.2), delay=0.1)
    source = DelayedImplicitJointController(cfg, make_joint("source"), "source_input", mode)
    mimic = MimicJointController(
        MimicJointControllerCfg(mimic="source", control_sign=-1.0),
        make_joint("mimic"),
        "mimic_input",
        source,
    )
    for step, (command, expected) in enumerate([(0.1, 0.0), (0.3, 0.0), (-0.3, 0.3), (0.1, -0.3)]):
        if mode == CommandMode.VELOCITY:
            joint_controller_simulation.setTimeStamp(step * 0.1)
            source.set_target(velocity=command)
        else:
            joint_controller_simulation.setTimeStamp(step * 0.1)
            source.set_target(effort=command)
        joint_controller_simulation.setTimeStamp(step * 0.1)
        assert source.compute() == pytest.approx(expected)
        joint_controller_simulation.setTimeStamp(step * 0.1)
        assert mimic.compute() == pytest.approx(-expected)

    source.reset()
    assert source.compute() == 0.0


def test_position_commands_ignore_velocity_and_effort_deadbands():
    cfg = ImplicitJointControllerCfg(velocity_deadband=(-1.0, 1.0), effort_deadband=(-1.0, 1.0))
    controller = ImplicitJointController(cfg, make_joint("joint"), "joint_input", CommandMode.POSITION)
    controller.set_target(position=0.1)
    assert controller.compute() == pytest.approx(0.1)


@pytest.mark.parametrize("command, expected", [(-0.3, -0.3), (-0.1, 0.0), (0.2, 0.0), (0.3, 0.0), (0.4, 0.4)])
def test_asymmetric_velocity_deadband(command, expected):
    cfg = ImplicitJointControllerCfg(velocity_deadband=(-0.1, 0.3))
    controller = ImplicitJointController(cfg, make_joint("joint"), "joint_input", CommandMode.VELOCITY)
    controller.set_target(velocity=command)
    assert controller.compute() == pytest.approx(expected)
    assert controller.target.velocity == command


@pytest.mark.parametrize("command, expected", [(-0.3, -0.3), (-0.1, 0.0), (0.2, 0.0), (0.3, 0.0), (0.4, 0.4)])
def test_asymmetric_effort_deadband(command, expected):
    cfg = ImplicitJointControllerCfg(effort_deadband=(-0.1, 0.3))
    joint = make_joint("joint")
    joint.control_sign = -1.0
    controller = ImplicitJointController(cfg, joint, "joint_input", CommandMode.EFFORT)
    controller.set_target(effort=command)
    assert controller.compute() == pytest.approx(-expected)
    assert controller.target.effort == command


@pytest.mark.parametrize("cfg_type", [ImplicitJointControllerCfg, DelayedImplicitJointControllerCfg])
@pytest.mark.parametrize("field", ["velocity_deadband", "effort_deadband"])
@pytest.mark.parametrize("interval", [(0.1, 0.2), (-0.2, -0.1), (0.2, -0.1), (0.0,), (0.0, 0.1, 0.2)])
def test_deadband_validation_rejects_invalid_intervals(cfg_type, field, interval):
    with pytest.raises(ValueError, match=field):
        cfg_type(**{field: interval}).validate()


@pytest.mark.parametrize("cfg_type", [ImplicitJointControllerCfg, DelayedImplicitJointControllerCfg])
@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("value", [float("inf"), -float("inf"), float("nan")])
def test_velocity_bounds_reject_nonfinite_values(cfg_type, index, value):
    bounds = (value, None) if index == 0 else (None, value)
    with pytest.raises(ValueError, match="velocity_limits"):
        cfg_type(velocity_limits=bounds).validate()


def test_velocity_bounds_reject_reversed_interval():
    with pytest.raises(ValueError, match="velocity_limits"):
        ImplicitJointControllerCfg(velocity_limits=(0.2, -0.1)).validate()


@pytest.mark.parametrize("cfg_type", [ImplicitJointControllerCfg, DelayedImplicitJointControllerCfg])
@pytest.mark.parametrize(
    "bounds, field",
    [
        ((0.1, None), "lower"),
        ((0.1, 0.5), "lower"),
        ((None, -0.1), "upper"),
        ((-0.5, -0.1), "upper"),
    ],
)
def test_velocity_bounds_reject_intervals_excluding_zero(cfg_type, bounds, field):
    lower, upper = bounds
    with pytest.raises(ValueError, match=field):
        cfg_type(velocity_limits=(lower, upper)).validate()


@pytest.mark.parametrize("cfg_type", [ImplicitJointControllerCfg, DelayedImplicitJointControllerCfg])
@pytest.mark.parametrize("bounds", [(), (None,), (None, None, None)])
def test_velocity_limits_reject_invalid_interval_lengths(cfg_type, bounds):
    with pytest.raises(ValueError, match="velocity_limits"):
        cfg_type(velocity_limits=bounds).validate()


@pytest.mark.parametrize("cfg_type", [ImplicitJointControllerCfg, DelayedImplicitJointControllerCfg])
@pytest.mark.parametrize("bounds", [(-0.2, 0.5), (None, 0.5), (-0.2, None), (0.0, None), (None, 0.0), (0.0, 0.0)])
def test_velocity_bounds_preserve_deadband_stop_command(cfg_type, bounds):
    lower, upper = bounds
    cfg = cfg_type(velocity_limits=(lower, upper), velocity_deadband=(-0.1, 0.2))
    controller = cfg.class_type(cfg, make_joint("joint"), "joint_input", CommandMode.VELOCITY)
    controller.set_target(velocity=0.15)
    assert controller.compute() == 0.0
    assert controller.target.velocity == 0.15


@pytest.mark.parametrize("bounds", [(-0.2, 0.5), (None, 0.5), (-0.2, None), (0.0, None), (None, 0.0), (0.0, 0.0)])
@pytest.mark.parametrize("command", [-0.8, -0.1, 0.0, 0.3, 0.8])
def test_velocity_bounds_clip_independently(bounds, command):
    lower, upper = bounds
    cfg = ImplicitJointControllerCfg(velocity_limits=(lower, upper))
    controller = ImplicitJointController(cfg, make_joint("joint"), "joint_input", CommandMode.VELOCITY)
    controller.set_target(velocity=command)
    expected = max(lower, command) if lower is not None else command
    expected = min(upper, expected) if upper is not None else expected
    assert controller.compute() == pytest.approx(expected)
    assert controller.target.velocity == command


@pytest.mark.parametrize("mode", list(CommandMode))
@pytest.mark.parametrize("delay", [0.0, 0.237])
def test_single_delayed_command_activates_without_later_input(joint_controller_simulation, mode, delay):
    controller = DelayedImplicitJointController(
        DelayedImplicitJointControllerCfg(delay=delay), make_joint("joint"), "input", mode
    )
    field = mode.name.lower()
    joint_controller_simulation.setTimeStamp(2.0)
    controller.set_target(**{field: 0.7})
    due = 2.0 + delay
    joint_controller_simulation.setTimeStamp(due - 1e-8)
    assert controller.compute() == 0.0
    joint_controller_simulation.setTimeStamp(due)
    assert controller.compute() == pytest.approx(0.7)
    assert controller.compute() == pytest.approx(0.7)
    joint_controller_simulation.setTimeStamp(due + 1.0)
    assert controller.compute() == pytest.approx(0.7)


@pytest.mark.parametrize("dt", [0.01, 1 / 60, 0.04])
@pytest.mark.parametrize("command_interval", [1, 3, 7])
def test_delay_is_independent_of_physics_timestep_and_command_rate(joint_controller_simulation, dt, command_interval):
    delay = 0.237
    controller = DelayedImplicitJointController(
        DelayedImplicitJointControllerCfg(delay=delay), make_joint("joint"), "input", CommandMode.VELOCITY
    )
    submitted = []
    for step in range(100):
        timestamp = step * dt
        if step % command_interval == 0:
            command = float(step + 1)
            submitted.append((timestamp + delay, command))
            joint_controller_simulation.setTimeStamp(timestamp)
            controller.set_target(velocity=command)
        expected = next((value for due, value in reversed(submitted) if due <= timestamp + 1e-12), 0.0)
        joint_controller_simulation.setTimeStamp(timestamp)
        assert controller.compute() == expected


@pytest.mark.parametrize("start", [0.0, 1e6])
def test_delay_boundary_tolerance_is_absolute(joint_controller_simulation, start):
    controller = DelayedImplicitJointController(
        DelayedImplicitJointControllerCfg(delay=0.3 + 5e-13), make_joint("joint"), "input", CommandMode.VELOCITY
    )
    joint_controller_simulation.setTimeStamp(start)
    controller.set_target(velocity=1.0)
    joint_controller_simulation.setTimeStamp(start + 0.3 - 1e-8)
    assert controller.compute() == 0.0
    joint_controller_simulation.setTimeStamp(start + 0.3)
    assert controller.compute() == 1.0


@pytest.mark.parametrize("mode", list(CommandMode))
def test_delayed_snapshots_preserve_order_and_mimic_output_after_reset_and_clock_rewind(
    joint_controller_simulation, mode
):
    joint = make_joint("source")
    source = DelayedImplicitJointController(DelayedImplicitJointControllerCfg(delay=0.2), joint, "input", mode)
    mimic = MimicJointController(
        MimicJointControllerCfg(mimic="source", control_sign=-1.0), make_joint("mimic"), "mimic_input", source
    )
    field = mode.name.lower()
    joint_controller_simulation.setTimeStamp(9.0)
    mimic.set_target(**{field: 0.3})
    joint_controller_simulation.setTimeStamp(9.1)
    mimic.set_target(**{field: 0.5})
    joint_controller_simulation.setTimeStamp(9.1)
    mimic.set_target(**{field: 0.7})
    # A future snapshot must not mutate the effective target or earlier snapshots.
    joint_controller_simulation.setTimeStamp(10.0)
    mimic.set_target(**{field: 0.9})
    joint_controller_simulation.setTimeStamp(9.2)
    assert mimic.compute() == pytest.approx(-0.3)
    assert source.compute() == pytest.approx(0.3)
    joint_controller_simulation.setTimeStamp(9.3)
    assert mimic.compute() == pytest.approx(-0.7)
    assert source.compute() == pytest.approx(0.7)
    source.reset()
    mimic.reset()
    reset_target = joint.position if mode == CommandMode.POSITION else 0.0
    joint_controller_simulation.setTimeStamp(0.0)
    assert source.compute() == pytest.approx(reset_target)
    source.set_target(**{field: 0.4})
    joint_controller_simulation.setTimeStamp(0.199)
    assert source.compute() == pytest.approx(reset_target)
    joint_controller_simulation.setTimeStamp(0.2)
    assert mimic.compute() == pytest.approx(-0.4)
    joint_controller_simulation.setTimeStamp(11.0)
    assert source.compute() == pytest.approx(0.4)


def test_multiple_eligible_commands_use_latest_submission(joint_controller_simulation):
    controller = DelayedImplicitJointController(
        DelayedImplicitJointControllerCfg(delay=0.2), make_joint("joint"), "input", CommandMode.VELOCITY
    )
    for timestamp, value in [(0.0, 0.3), (0.1, 0.5), (0.1, 0.7)]:
        joint_controller_simulation.setTimeStamp(timestamp)
        controller.set_target(velocity=value)
    joint_controller_simulation.setTimeStamp(1.0)
    assert controller.compute() == 0.7

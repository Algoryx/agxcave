import agx
import pytest
from agxPythonModules.agxRender.environment import simulation
from openplx.Physics.Signals import (
    AngleInput,
    AngularVelocity1DInput,
    Force1DInput,
    LinearVelocity1DInput,
    Position1DInput,
    Torque1DInput,
)

from agxcave.agxenvs.assets import ArticulationCfg
from agxcave.agxenvs.control.controller_builder import build_controllers
from agxcave.agxenvs.control.controllers import (
    CommandMode,
    DelayedImplicitJointControllerCfg,
    ImplicitJointControllerCfg,
    MimicJointControllerCfg,
)
from agxcave.agxenvs.control.joint import Affine, AGXConstraints, Joint, JointType
from agxcave.agxenvs.control.signals import Signals


pytestmark = pytest.mark.usefixtures("sim_ctx")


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


def make_input_signal(signal_name: str, signal_type: type) -> object:
    signal = signal_type()
    signal.getName = lambda: signal_name
    return signal


def make_signals(*aliases: str, signal_type: type = LinearVelocity1DInput, signal_name: str | None = None) -> Signals:
    """Create a real Signals instance without requiring an OpenPLX-loaded scene.

    build_controllers only needs the input alias mapping, while Signals.__init__
    requires a full OpenPLX load result and simulation context.
    """
    signals = Signals.__new__(Signals)
    signals.inputs = {alias: make_input_signal(signal_name or alias, signal_type) for alias in aliases}
    return signals


@pytest.fixture()
def test_setup(sim_ctx) -> tuple[Joint, Joint, Signals, ArticulationCfg]:
    source_joint = make_joint("source_joint")
    mimic_joint = make_joint("mimic_joint")

    signals = make_signals(
        "source_joint_input",
        "mimic_joint_input",
        signal_type=LinearVelocity1DInput,
    )

    cfg = ArticulationCfg(
        controllers={
            source_joint.name: ImplicitJointControllerCfg(
                stiffness=10.0,
                damping=2.0,
                locked_at_zero_speed=True,
            ),
            mimic_joint.name: MimicJointControllerCfg(
                mimic=source_joint.name,
                control_sign=-1.0,
            ),
        }
    )

    return source_joint, mimic_joint, signals, cfg


def test_joint_with_mimic_controller_should_inherit_joint_properties(
    sim_ctx,
    test_setup: tuple[Joint, Joint, Signals, ArticulationCfg],
):
    source_joint, mimic_joint, signals, cfg = test_setup

    build_controllers(
        [source_joint, mimic_joint],
        signals,
        cfg,
    )

    assert mimic_joint.actuator_stiffness == source_joint.actuator_stiffness == 10.0
    assert source_joint.actuator_attenuation == pytest.approx(2.0 / (10.0 * sim_ctx.sim.getTimeStep()))
    assert mimic_joint.actuator_attenuation == source_joint.actuator_attenuation
    assert mimic_joint.actuator_locked_at_zero_speed is True


def test_mimic_controller_should_mimic_source_controller(
    test_setup: tuple[Joint, Joint, Signals, ArticulationCfg],
):
    source_joint, mimic_joint, signals, cfg = test_setup

    controllers = build_controllers(
        [source_joint, mimic_joint],
        signals,
        cfg,
    )

    source_controller = controllers[source_joint.name]
    mimic_controller = controllers[mimic_joint.name]

    source_controller.set_target(velocity=3.0)

    assert source_controller.compute() == 3.0
    assert mimic_controller.compute() == -3.0


@pytest.mark.parametrize("signal_type", [LinearVelocity1DInput, AngularVelocity1DInput])
def test_controller_builder_should_resolve_velocity_command_mode(
    signal_type: type,
    test_setup: tuple[Joint, Joint, Signals, ArticulationCfg],
):
    source_joint, mimic_joint, _, cfg = test_setup
    signals = make_signals(
        "source_joint_input",
        "mimic_joint_input",
        signal_type=signal_type,
    )

    controllers = build_controllers(
        [source_joint, mimic_joint],
        signals,
        cfg,
    )

    assert controllers[source_joint.name].command_mode is CommandMode.VELOCITY
    assert controllers[mimic_joint.name].command_mode is CommandMode.VELOCITY


@pytest.mark.parametrize("signal_type", [AngleInput, Position1DInput])
def test_controller_builder_should_resolve_position_command_mode(
    signal_type: type,
):
    joint = make_joint("joint")
    signals = make_signals("joint_input", signal_type=signal_type)
    cfg = ArticulationCfg(controllers={joint.name: ImplicitJointControllerCfg()})

    controllers = build_controllers([joint], signals, cfg)

    assert controllers[joint.name].command_mode is CommandMode.POSITION


@pytest.mark.parametrize("signal_type", [Torque1DInput, Force1DInput])
def test_controller_builder_should_resolve_effort_command_mode(
    signal_type: type,
):
    joint = make_joint("joint")
    signals = make_signals("joint_input", signal_type=signal_type)
    cfg = ArticulationCfg(controllers={joint.name: ImplicitJointControllerCfg()})

    controllers = build_controllers([joint], signals, cfg)

    assert controllers[joint.name].command_mode is CommandMode.EFFORT


@pytest.mark.parametrize("signal_type", [AngleInput, Position1DInput])
@pytest.mark.parametrize(
    ("scale", "offset", "target", "expected"),
    [
        (1.0, 0.0, 3.0, 3.0),
        (2.0, 0.0, 3.0, 1.5),
        (2.0, 1.0, 3.0, 1.0),
        (-2.0, 1.0, 3.0, -1.0),
    ],
)
def test_position_controller_should_convert_affine_target_to_native_position(
    signal_type, scale, offset, target, expected
):
    joint = make_joint("joint")
    joint.affine = Affine(scale=scale, offset=offset)
    signals = make_signals("joint_input", signal_type=signal_type)
    cfg = ArticulationCfg(controllers={joint.name: ImplicitJointControllerCfg()})
    controller = build_controllers([joint], signals, cfg)[joint.name]

    controller.set_target(position=target)

    assert controller.compute() == pytest.approx(expected)


@pytest.mark.parametrize("signal_type", [AngularVelocity1DInput, LinearVelocity1DInput])
@pytest.mark.parametrize("control_sign", [1.0, -1.0])
@pytest.mark.parametrize("offset", [0.0, 1.0])
@pytest.mark.parametrize(
    ("scale", "target", "expected"),
    [
        (1.0, 0.6, 0.6),
        (2.0, 0.6, 0.3),
        (-2.0, 0.6, -0.3),
        (2.0, -0.6, -0.3),
        (2.0, 0.0, 0.0),
        (-2.0, 0.0, 0.0),
    ],
)
def test_velocity_controller_should_convert_affine_target_to_native_velocity(
    signal_type, control_sign, offset, scale, target, expected
):
    joint = make_joint("joint")
    joint.affine = Affine(scale=scale, offset=offset)
    joint.control_sign = control_sign
    signals = make_signals("joint_input", signal_type=signal_type)
    cfg = ArticulationCfg(controllers={joint.name: ImplicitJointControllerCfg(control_sign=control_sign)})
    controller = build_controllers([joint], signals, cfg)[joint.name]

    controller.set_target(velocity=target)

    assert controller.compute() == pytest.approx(expected * control_sign)


@pytest.mark.parametrize("signal_type", [AngleInput, Torque1DInput])
@pytest.mark.parametrize("affine_scale", [2.0, -2.0])
@pytest.mark.parametrize(
    "lower, upper, velocity, limit, direction",
    [
        (-0.4, 1.0, 1.5, 1.0, -1.0),
        (-0.4, 1.0, -0.5, -0.4, 1.0),
        (None, 1.0, 1.0, 1.0, -1.0),
        (-0.4, None, -0.4, -0.4, 1.0),
        (0.0, None, -0.1, 0.0, 1.0),
        (None, 0.0, 0.1, 0.0, -1.0),
        (None, 1.0, -1.5, None, None),
        (-0.4, None, 1.5, None, None),
        (-0.4, 1.0, 0.0, None, None),
    ],
)
def test_position_and_effort_controllers_enforce_velocity_limits(
    monkeypatch: pytest.MonkeyPatch,
    signal_type,
    affine_scale,
    lower,
    upper,
    velocity,
    limit,
    direction,
):
    joint = make_joint("joint")
    joint.affine = Affine(scale=affine_scale, offset=1.0)
    joint.control_sign = -1.0
    signals = make_signals("joint_input", signal_type=signal_type)
    cfg = ArticulationCfg(controllers={joint.name: ImplicitJointControllerCfg(velocity_limits=(lower, upper))})
    controller = build_controllers([joint], signals, cfg)[joint.name]
    monkeypatch.setattr(Joint, "velocity", property(lambda _joint: velocity))

    if signal_type == AngleInput:
        controller.set_target(position=3.0)
        assert controller.compute() == pytest.approx(2.0 / affine_scale)
    else:
        controller.set_target(effort=3.0)
        assert controller.compute() == -3.0

    motor = joint.constraints.main_motor
    assert motor.getEnable() is (limit is not None)
    if limit is not None:
        assert motor.getSpeed() == pytest.approx(-limit / affine_scale)
        force_range = motor.getForceRange()
        if -direction / affine_scale > 0.0:
            assert force_range.lower() == 0.0
            assert force_range.upper() == float("inf")
        else:
            assert force_range.lower() == -float("inf")
            assert force_range.upper() == 0.0


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        (1.5, -1.0),
        (-1.5, 1.0),
    ],
)
@pytest.mark.parametrize("affine_scale", [1.0, 2.0, -2.0])
def test_velocity_controller_limits_output_and_preserves_target(
    target: float,
    expected: float,
    affine_scale: float,
):
    joint = make_joint("joint")
    joint.affine = Affine(scale=affine_scale, offset=1.0)
    joint.control_sign = -1.0
    signals = make_signals("joint_input", signal_type=AngularVelocity1DInput)
    cfg = ArticulationCfg(controllers={joint.name: ImplicitJointControllerCfg(velocity_limits=(-1.0, 1.0))})
    controller = build_controllers([joint], signals, cfg)[joint.name]

    controller.set_target(velocity=target)

    assert controller.compute() == pytest.approx(joint.affine.inv_map_velocity(expected))
    assert controller.target.velocity == target


@pytest.mark.parametrize(
    ("signal_type", "controller_cfg", "expected_attr", "expected_value"),
    [
        (AngleInput, ImplicitJointControllerCfg(), "position", "joint_position"),
        (Position1DInput, ImplicitJointControllerCfg(), "position", "joint_position"),
        (LinearVelocity1DInput, ImplicitJointControllerCfg(), "velocity", 0.0),
        (AngularVelocity1DInput, DelayedImplicitJointControllerCfg(delay=0.0), "velocity", 0.0),
        (Force1DInput, ImplicitJointControllerCfg(), "effort", 0.0),
        (Torque1DInput, ImplicitJointControllerCfg(), "effort", 0.0),
    ],
)
def test_controller_reset_should_initialize_default_target(
    signal_type: type,
    controller_cfg: ImplicitJointControllerCfg,
    expected_attr: str,
    expected_value: float | str,
):
    joint = make_joint("joint")
    signals = make_signals("joint_input", signal_type=signal_type)
    cfg = ArticulationCfg(controllers={joint.name: controller_cfg})

    controller = build_controllers([joint], signals, cfg)[joint.name]
    controller.set_target(position=1.0, velocity=2.0, effort=3.0)

    controller.reset()

    expected = joint.position if expected_value == "joint_position" else expected_value
    assert getattr(controller.target, expected_attr) == expected

    for attr in {"position", "velocity", "effort"} - {expected_attr}:
        assert getattr(controller.target, attr) is None

import gc
import importlib.util
import sys
import types
import weakref
from pathlib import Path

import gymnasium as gym
import pytest
import torch


def _make_module(name: str, **attributes: object) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    return module


class FakeSimulation:
    def __init__(self):
        self.timestamp = 0.0
        self.dt = 0.1

    def getTimeStamp(self):
        return self.timestamp

    def getTimeStep(self):
        return self.dt


class FakeApplication:
    def __init__(self):
        self.closed = False
        self.render_steps = 0
        self.listeners = []

    def addListener(self, listener):
        self.listeners.append(listener)

    def render_frame(self):
        for listener in self.listeners:
            listener.preFrame(self)

    def done(self):
        return self.closed

    def executeOneStepWithGraphics(self, timer):
        self.render_frame()
        self.render_steps += 1


class DummyEnv(gym.Env):
    action_space = gym.spaces.Discrete(1)
    observation_space = gym.spaces.Discrete(10)

    def __init__(self, sim: FakeSimulation, advances: bool = True):
        super().__init__()
        self.sim = sim
        self.advances = advances
        self.step_count = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0
        return 0, {}

    def step(self, action):
        self.step_count += 1
        if self.advances:
            self.sim.timestamp += self.sim.dt
        return self.step_count, 1.0, False, False, {}


class CommandDummyEnv(DummyEnv):
    def __init__(self, sim: FakeSimulation):
        super().__init__(sim)
        self.step_dt = 0.2
        self.viewer: object | None = None
        self.scene = types.SimpleNamespace(scene_decorator=None)
        self.command_manager = types.SimpleNamespace(
            command=torch.zeros(3, dtype=torch.float32),
            override=None,
        )
        self.command_manager.get_command = lambda _name: self.command_manager.command
        self.command_manager.set_override = self._set_command_override

    def _set_command_override(self, _name, command):
        self.command_manager.override = command.clone()


@pytest.fixture()
def wrappers_module(monkeypatch):
    sim = FakeSimulation()
    app = FakeApplication()
    binds = []

    class HighAccuracyTimer:
        def __init__(self, enabled):
            self.enabled = enabled

    agx_module = _make_module("agx", HighAccuracyTimer=HighAccuracyTimer)
    agx_osg_module = _make_module(
        "agxOSG",
        ExampleApplicationListener=type("ExampleApplicationListener", (), {}),
        ExampleApplication=FakeApplication,
    )

    environment_module = _make_module(
        "agxPythonModules.agxRender.environment",
        simulation=lambda: sim,
        application=lambda: app,
    )

    callback_module = _make_module(
        "agxPythonModules.utils.callbacks",
        KeyboardCallback=types.SimpleNamespace(
            Mode=types.SimpleNamespace(NATIVE="native"),
            KEY_Page_Up="page_up",
            bind=lambda **kwargs: binds.append(kwargs),
        ),
    )

    class ExitException(Exception):
        pass

    sim_context_module = _make_module("agxcave.agxenvs.sim.simulation_context", ExitException=ExitException)

    class KeyboardCommandControlCfg:
        class CommandKeyMappingCfg:
            pass

    class JoystickCommandControlCfg:
        class CameraControlCfg:
            pass

        class CommandAxisMappingCfg:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        class CommandTriggerMappingCfg:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

    command_control_cfg_module = _make_module(
        "agxcave.agxenvs.ui.command_control_cfg",
        KeyboardCommandControlCfg=KeyboardCommandControlCfg,
        JoystickCommandControlCfg=JoystickCommandControlCfg,
    )

    class FakeJoystick:
        latest = None

        def __init__(self, fallback_input_map=None):
            self.fallback_input_map = fallback_input_map
            self.axis_values = {}
            self.trigger_values = {}
            self.hat_values = {}
            self.button_values = {}
            self.reserved_axes = []
            self.reserved_hats = []
            self.reserved_buttons = []
            type(self).latest = self

        def reserve_analog(self, axis, naming_convention):
            self.reserved_axes.append((axis, naming_convention))

        def reserve_button(self, button, naming_convention):
            self.reserved_buttons.append((button, naming_convention))

        def reserve_hat(self, axis):
            self.reserved_hats.append(axis)

        def read_thumbstick(self, axis):
            return self.axis_values.get(axis, 0.0)

        def read_trigger(self, trigger):
            return self.trigger_values.get(trigger, 0.0)

        def read_button(self, button):
            return self.button_values.get(button, False)

        def read_hat(self, axis):
            return self.hat_values.get(axis, 0.0)

        def is_close_event(self, event):
            return event.type == "joystick_close"

        def is_terminate_episode_event(self, event):
            return event.type == "joystick_reset"

    joystick_control_module = _make_module("agxcave.agxenvs.ui.teleoperation.joystick.control", Joystick=FakeJoystick)
    viewer_module = _make_module("agxcave.agxenvs.ui.viewer", Viewer=object)

    class StepContext:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    scene_decorator_module = _make_module("agxcave.agxenvs.scene.scene_decorator", StepContext=StepContext)

    parent_modules = [
        "agxPythonModules",
        "agxPythonModules.agxRender",
        "agxPythonModules.utils",
        "agxcave.agxenvs",
        "agxcave.agxenvs.sim",
        "agxcave.agxenvs.ui",
        "agxcave.agxenvs.ui.teleoperation",
        "agxcave.agxenvs.ui.teleoperation.joystick",
        "agxcave.agxenvs.scene",
    ]
    for module_name in parent_modules:
        parent_module = types.ModuleType(module_name)
        parent_module.__path__ = []
        monkeypatch.setitem(sys.modules, module_name, parent_module)

    monkeypatch.setitem(sys.modules, "agx", agx_module)
    monkeypatch.setitem(
        sys.modules,
        "agxRender",
        _make_module(
            "agxRender",
            viewerSessionShouldStep=lambda: True,
            stepViewerSessionFrame=lambda: not app.closed,
        ),
    )
    monkeypatch.setitem(sys.modules, "agxOSG", agx_osg_module)
    monkeypatch.setitem(sys.modules, "agxPythonModules.agxRender.environment", environment_module)
    monkeypatch.setitem(sys.modules, "agxPythonModules.utils.callbacks", callback_module)
    monkeypatch.setitem(sys.modules, "agxcave.agxenvs.sim.simulation_context", sim_context_module)
    monkeypatch.setitem(sys.modules, "agxcave.agxenvs.ui.command_control_cfg", command_control_cfg_module)
    monkeypatch.setitem(sys.modules, "agxcave.agxenvs.ui.teleoperation.joystick.control", joystick_control_module)
    monkeypatch.setitem(sys.modules, "agxcave.agxenvs.ui.viewer", viewer_module)
    monkeypatch.setitem(sys.modules, "agxcave.agxenvs.scene.scene_decorator", scene_decorator_module)
    events = []
    pygame_module = _make_module(
        "pygame",
        QUIT="window_close",
        event=types.SimpleNamespace(pump=lambda: None, get=lambda: events.copy()),
    )
    monkeypatch.setitem(sys.modules, "pygame", pygame_module)

    module_name = "_agxcave_test_sb3_wrappers"
    monkeypatch.delitem(sys.modules, module_name, raising=False)
    wrappers_path = Path(__file__).resolve().parents[1] / "agxcave" / "agxrl" / "sb3" / "wrappers.py"
    spec = importlib.util.spec_from_file_location(module_name, wrappers_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)

    realtime_path = Path(__file__).resolve().parents[1] / "agxcave" / "agxenvs" / "realtime_wrapper.py"
    realtime_spec = importlib.util.spec_from_file_location("_agxcave_test_realtime", realtime_path)
    assert realtime_spec is not None and realtime_spec.loader is not None
    realtime_module = importlib.util.module_from_spec(realtime_spec)
    realtime_spec.loader.exec_module(realtime_module)

    return types.SimpleNamespace(
        module=module, realtime=realtime_module, sim=sim, app=app, binds=binds, joystick=FakeJoystick, events=events
    )


def install_clock(monkeypatch, wrappers, clock_values):
    values = iter(clock_values)
    sleeps = []

    def perf_counter():
        return next(values)

    monkeypatch.setattr(
        wrappers, "time", types.SimpleNamespace(perf_counter=perf_counter, monotonic=perf_counter, sleep=sleeps.append)
    )
    return sleeps


def test_realtime_wrapper_sleeps_until_wall_clock_matches_simulation_time(wrappers_module, monkeypatch):
    wrappers = wrappers_module.realtime
    sleeps = install_clock(monkeypatch, wrappers, [99.0, 100.0, 100.0, 100.02, 100.02, 100.099, 100.1])

    env = wrappers.RealtimeWrapper(DummyEnv(wrappers_module.sim))
    env.reset()
    env.step(0)
    env.step(0)

    assert sleeps == pytest.approx([0.079])


@pytest.mark.parametrize(("factor", "expected_sleep"), [(0.5, 0.179), (2.0, 0.029)])
def test_realtime_wrapper_scales_simulation_time(wrappers_module, monkeypatch, factor, expected_sleep):
    wrappers = wrappers_module.realtime
    target = 100.0 + 0.1 / factor
    sleeps = install_clock(monkeypatch, wrappers, [99.0, 100.0, 100.0, 100.02, 100.02, target - 0.001, target])
    env = wrappers.RealtimeWrapper(DummyEnv(wrappers_module.sim), real_time_factor=factor)
    env.reset()
    env.step(0)
    env.step(0)
    assert sleeps == pytest.approx([expected_sleep])


def test_realtime_wrapper_limits_spin_wait_at_slow_speeds(wrappers_module, monkeypatch):
    wrappers = wrappers_module.realtime
    sleeps = install_clock(monkeypatch, wrappers, [0.0, 0.0, 0.0, 0.0, 0.0, 99.99, 99.9995, 100.0])
    env = wrappers.RealtimeWrapper(DummyEnv(wrappers_module.sim), real_time_factor=0.001)
    env._sleep_overshoots.append(0.1)

    env.reset()
    env.step(0)
    env.step(0)

    assert sleeps == pytest.approx([99.99])


@pytest.mark.parametrize("factor", [0, -1, float("nan"), float("inf")])
def test_realtime_wrapper_rejects_invalid_factor(wrappers_module, factor):
    with pytest.raises(ValueError, match="real_time_factor"):
        wrappers_module.realtime.RealtimeWrapper(DummyEnv(wrappers_module.sim), real_time_factor=factor)


def test_realtime_wrapper_resets_reference_when_simulation_does_not_advance(wrappers_module, monkeypatch):
    wrappers = wrappers_module.realtime
    sleeps = install_clock(monkeypatch, wrappers, [10.0, 20.0, 20.0, 50.0, 50.0, 50.02, 50.02, 50.099, 50.1])

    base_env = DummyEnv(wrappers_module.sim, advances=False)
    env = wrappers.RealtimeWrapper(base_env)
    env.reset()
    env.step(0)

    base_env.advances = True
    env.step(0)
    env.step(0)

    assert sleeps == pytest.approx([0.079])


def test_realtime_guard_adapts_and_bounds_overshoot(wrappers_module, monkeypatch):
    wrappers = wrappers_module.realtime
    install_clock(monkeypatch, wrappers, [0.0])
    env = wrappers.RealtimeWrapper(DummyEnv(wrappers_module.sim))

    assert env._spin_guard() == pytest.approx(0.001)
    env._sleep_overshoots.extend([0.00002] * 19 + [0.002])
    assert env._spin_guard() == pytest.approx(0.0001)
    env._sleep_overshoots.append(0.003)
    assert env._spin_guard() == pytest.approx(0.002)
    env._sleep_overshoots.clear()
    env._sleep_overshoots.append(0.1)
    assert env._spin_guard() == pytest.approx(0.01)
    env.real_time_factor = 1000
    assert env._spin_guard() == pytest.approx(0.1 / 1000 / 4)


def test_realtime_guard_records_oversleep_but_not_spin_only_wait(wrappers_module, monkeypatch):
    wrappers = wrappers_module.realtime
    sleeps = install_clock(monkeypatch, wrappers, [0.0, 0.0, 0.0, 0.092, 0.1, 0.9995, 1.0])
    env = wrappers.RealtimeWrapper(DummyEnv(wrappers_module.sim))

    env._wait_until(0.1, 0.01)
    assert sleeps == pytest.approx([0.09])
    assert list(env._sleep_overshoots) == pytest.approx([0.002])
    env._wait_until(1.0, 0.01)
    assert len(env._sleep_overshoots) == 1


def test_realtime_guard_preserves_recent_samples_on_reset(wrappers_module, monkeypatch):
    wrappers = wrappers_module.realtime
    install_clock(monkeypatch, wrappers, [0.0, 0.0])
    env = wrappers.RealtimeWrapper(DummyEnv(wrappers_module.sim))
    env._sleep_overshoots.extend(range(130))

    env.reset()

    assert len(env._sleep_overshoots) == 128
    assert env._sleep_overshoots[0] == 2


def test_keyboard_listener_wrapper_does_not_use_wall_clock(wrappers_module, monkeypatch):
    wrappers = wrappers_module.module

    def fail_monotonic():
        raise AssertionError("KeyBoardListenerWrapper should not read wall-clock time")

    monkeypatch.setattr(wrappers, "time", types.SimpleNamespace(monotonic=fail_monotonic, sleep=lambda _: None))

    env = DummyEnv(wrappers_module.sim)
    wrapper = wrappers.KeyBoardListenerWrapper(env)
    obs, reward, done, truncated, info = wrapper.step(0)

    assert wrappers_module.binds == []
    assert obs == 1
    assert reward == 1.0
    assert done is False
    assert truncated is False
    assert info == {}
    assert not hasattr(wrapper, "_init_wall_clock_time")
    assert not hasattr(wrapper, "_dt")


def test_keyboard_listener_wrapper_can_pause_before_the_first_step(wrappers_module):
    wrappers = wrappers_module.module
    wrapper = wrappers.KeyBoardListenerWrapper(DummyEnv(wrappers_module.sim))

    assert wrapper.reset() == (0, {})
    wrapper.toggle_stepping()

    # Paused playback must return the reset result until simulation stepping
    # resumes, rather than returning the uninitialized ``None`` cache.
    assert wrapper.step(0) == (0, 0, False, False, {})
    assert wrapper.step(0) == (0, 0, False, False, {})

    wrapper.toggle_stepping()
    assert wrapper.step(0) == (1, 1.0, False, False, {})


def test_optional_realtime_wrapper_uses_realtime_by_default(wrappers_module, monkeypatch):
    wrappers = wrappers_module.realtime
    install_clock(monkeypatch, wrappers, [1.0])

    base_env = DummyEnv(wrappers_module.sim)
    env = wrappers.optional_realtime_wrapper(base_env)

    assert isinstance(env, wrappers.RealtimeWrapper)
    assert env.env is base_env


def test_optional_realtime_wrapper_can_disable_realtime(wrappers_module, monkeypatch):
    wrappers = wrappers_module.realtime

    def fail_perf_counter():
        raise AssertionError("RealtimeWrapper should not be created when real_time is disabled")

    monkeypatch.setattr(wrappers, "time", types.SimpleNamespace(perf_counter=fail_perf_counter, sleep=lambda _: None))

    base_env = DummyEnv(wrappers_module.sim)
    env = wrappers.optional_realtime_wrapper(base_env, real_time=False)

    assert env is base_env


def test_joystick_command_control_sets_direct_values_and_resets(wrappers_module):
    wrappers = wrappers_module.module
    env = CommandDummyEnv(wrappers_module.sim)
    forward_axis = "left-y"
    lateral_positive_trigger = "left-trigger"
    lateral_negative_trigger = "right-trigger"
    yaw_axis = "left-x"
    reset_button = "cross"
    cfg = types.SimpleNamespace(
        command_term_name="base_velocity",
        command_mappings={
            "lin_vel_x": wrappers.JoystickCommandControlCfg.CommandAxisMappingCfg(
                index=0,
                axis=forward_axis,
                deadzone=0.15,
                min_value=-1.0,
                max_value=2.0,
                is_inverted=True,
            ),
            "lin_vel_y": wrappers.JoystickCommandControlCfg.CommandTriggerMappingCfg(
                index=1,
                trigger_positive=lateral_positive_trigger,
                trigger_negative=lateral_negative_trigger,
                deadzone=0.05,
                min_value=-0.5,
                max_value=0.5,
            ),
            "ang_vel_z": wrappers.JoystickCommandControlCfg.CommandAxisMappingCfg(
                index=2,
                axis=yaw_axis,
                deadzone=0.15,
                min_value=-1.0,
                max_value=1.0,
                is_inverted=True,
            ),
        },
        camera_control=None,
        reset_button=reset_button,
        pause_button="square",
        single_step_button="triangle",
        joystick_naming_convention="Playstation 5",
        fallback_input_map=None,
    )
    wrapper = wrappers.JoystickCommandControlWrapper(env, cfg)
    joystick = wrappers_module.joystick.latest

    # A negative physical axis value is forward on this controller. The
    # configured inversion must therefore produce a positive direct command.
    joystick.axis_values[forward_axis] = -0.5
    wrapper.step(0)
    torch.testing.assert_close(env.command_manager.override, torch.tensor([1.0, 0.0, 0.0]))

    # Small stick drift must become a zero command, rather than a persistent
    # target from a previous frame.
    joystick.axis_values[forward_axis] = 0.1
    wrapper.step(0)
    torch.testing.assert_close(env.command_manager.override, torch.zeros(3))

    # Full backwards input reaches the configured negative range directly.
    joystick.axis_values[forward_axis] = 1.0
    wrapper.step(0)
    torch.testing.assert_close(env.command_manager.override, torch.tensor([-1.0, 0.0, 0.0]))

    # Sticks and triggers set the command from their current deflection.
    joystick.axis_values[forward_axis] = 0.0
    joystick.trigger_values[lateral_positive_trigger] = 0.25
    joystick.trigger_values[lateral_negative_trigger] = 0.75
    joystick.axis_values[yaw_axis] = -0.5
    wrapper.step(0)
    torch.testing.assert_close(env.command_manager.override, torch.tensor([0.0, -0.25, 0.5]))

    joystick.button_values[reset_button] = True
    wrapper.step(0)
    torch.testing.assert_close(env.command_manager.override, torch.zeros(3))
    assert joystick.reserved_axes == [
        (forward_axis, "Playstation 5"),
        (lateral_positive_trigger, "Playstation 5"),
        (lateral_negative_trigger, "Playstation 5"),
        (yaw_axis, "Playstation 5"),
    ]
    assert joystick.reserved_buttons == [
        (reset_button, "Playstation 5"),
    ]


def test_joystick_play_controls_manage_episode_and_viewer_stepping(wrappers_module):
    wrappers = wrappers_module.module
    env = CommandDummyEnv(wrappers_module.sim)
    cfg = types.SimpleNamespace(
        command_term_name="base_velocity",
        command_mappings={},
        camera_control=None,
        reset_button="cross",
        pause_button="square",
        single_step_button="triangle",
        joystick_naming_convention="Playstation 5",
        fallback_input_map=None,
    )
    command_wrapper = wrappers.JoystickCommandControlWrapper(env, cfg)
    keyboard_wrapper = wrappers.KeyBoardListenerWrapper(command_wrapper)
    wrapper = wrappers.JoystickPlayControlWrapper(keyboard_wrapper, cfg)
    joystick = wrappers_module.joystick.latest

    joystick.button_values["square"] = True
    wrapper.step(0)
    assert not keyboard_wrapper.environment_stepping_enabled

    # Holding the button must not toggle back to running on the next frame.
    wrapper.step(0)
    assert not keyboard_wrapper.environment_stepping_enabled

    joystick.button_values["square"] = False
    joystick.button_values["triangle"] = True
    obs, _reward, _done, _truncated, _info = wrapper.step(0)
    assert obs == 1
    assert not keyboard_wrapper.step_once

    wrappers_module.events.append(types.SimpleNamespace(type="joystick_reset"))
    _obs, _reward, done, truncated, _info = wrapper.step(0)
    assert done
    assert truncated

    wrappers_module.events.clear()
    wrappers_module.events.append(types.SimpleNamespace(type="joystick_close"))
    with pytest.raises(wrappers.ExitException, match="closed the application"):
        wrapper.step(0)


def test_joystick_play_controls_send_right_stick_and_dpad_to_orbit_camera(wrappers_module, monkeypatch):
    wrappers = wrappers_module.module
    install_clock(monkeypatch, wrappers, [10.0, 10.02, 10.04])
    env = CommandDummyEnv(wrappers_module.sim)
    camera_updates = []
    env.viewer = types.SimpleNamespace(
        camera_mode="orbit", apply_orbit_camera_delta=lambda **kwargs: camera_updates.append(kwargs)
    )
    camera_cfg = types.SimpleNamespace(
        orbit_yaw_axis="right-x",
        orbit_pitch_axis="right-y",
        zoom_hat_axis="y",
        orbit_rate=1.5,
        zoom_rate=1.5,
        deadzone=0.1,
        is_yaw_inverted=True,
        is_pitch_inverted=False,
    )
    cfg = types.SimpleNamespace(
        command_term_name="base_velocity",
        command_mappings={},
        camera_control=camera_cfg,
        reset_button="cross",
        pause_button="square",
        single_step_button="triangle",
        joystick_naming_convention="Playstation 5",
        fallback_input_map=None,
    )
    command_wrapper = wrappers.JoystickCommandControlWrapper(env, cfg)
    keyboard_wrapper = wrappers.KeyBoardListenerWrapper(command_wrapper)
    wrapper = wrappers.JoystickPlayControlWrapper(keyboard_wrapper, cfg)
    joystick = wrappers_module.joystick.latest

    joystick.axis_values["right-x"] = 0.5
    joystick.axis_values["right-y"] = -0.5
    joystick.hat_values["y"] = 1.0
    wrapper.step(0)
    wrapper.step(0)

    assert (
        camera_updates
        == [
            {
                "yaw_delta": pytest.approx(-0.015),
                "pitch_delta": pytest.approx(-0.015),
                "zoom_delta": pytest.approx(0.03),
                "dt": pytest.approx(0.02),
            }
        ]
        * 2
    )
    assert joystick.reserved_axes == [
        ("right-x", "Playstation 5"),
        ("right-y", "Playstation 5"),
    ]
    assert joystick.reserved_hats == ["y"]


def test_joystick_camera_listener_releases_references_on_close(wrappers_module, monkeypatch):
    wrappers = wrappers_module.module
    install_clock(monkeypatch, wrappers, [10.0, 10.02, 10.04])
    camera_updates = []

    class CameraViewer:
        camera_mode = "orbit"

        def apply_orbit_camera_delta(self, **kwargs):
            camera_updates.append(kwargs)

    env = CommandDummyEnv(wrappers_module.sim)
    viewer = CameraViewer()
    env.viewer = viewer
    camera_cfg = types.SimpleNamespace(
        orbit_yaw_axis="right-x",
        orbit_pitch_axis="right-y",
        zoom_hat_axis="y",
        orbit_rate=1.5,
        zoom_rate=1.5,
        deadzone=0.1,
        is_yaw_inverted=False,
        is_pitch_inverted=False,
    )
    cfg = types.SimpleNamespace(
        command_term_name="base_velocity",
        command_mappings={},
        camera_control=camera_cfg,
        reset_button="cross",
        pause_button="square",
        single_step_button="triangle",
        joystick_naming_convention="Playstation 5",
        fallback_input_map=None,
    )
    command_wrapper = wrappers.JoystickCommandControlWrapper(env, cfg)
    keyboard_wrapper = wrappers.KeyBoardListenerWrapper(command_wrapper)
    wrapper = wrappers.JoystickPlayControlWrapper(keyboard_wrapper, cfg)
    joystick = wrappers_module.joystick.latest
    joystick.axis_values["right-x"] = 0.5
    viewer_ref = weakref.ref(viewer)
    joystick_ref = weakref.ref(joystick)

    listener = wrapper._camera_listener
    wrapper.step(0)
    assert len(camera_updates) == 1

    wrapper.close()
    listener.update()
    assert len(camera_updates) == 1

    wrappers_module.joystick.latest = None
    wrappers_module.binds.clear()
    del wrapper, keyboard_wrapper, command_wrapper, env, viewer, joystick
    gc.collect()
    assert viewer_ref() is None
    assert joystick_ref() is None


def test_joystick_camera_control_requires_orbit_camera_at_construction(wrappers_module):
    wrappers = wrappers_module.module
    env = CommandDummyEnv(wrappers_module.sim)
    env.viewer = types.SimpleNamespace(camera_mode="free", apply_orbit_camera_delta=lambda **kwargs: None)
    camera_cfg = types.SimpleNamespace(
        orbit_yaw_axis="right-x",
        orbit_pitch_axis="right-y",
        zoom_hat_axis="y",
        orbit_rate=1.5,
        zoom_rate=1.5,
        deadzone=0.1,
        is_yaw_inverted=False,
        is_pitch_inverted=False,
    )
    cfg = types.SimpleNamespace(
        command_term_name="base_velocity",
        command_mappings={},
        camera_control=camera_cfg,
        reset_button="cross",
        pause_button="square",
        single_step_button="triangle",
        joystick_naming_convention="Playstation 5",
        fallback_input_map=None,
    )
    command_wrapper = wrappers.JoystickCommandControlWrapper(env, cfg)
    keyboard_wrapper = wrappers.KeyBoardListenerWrapper(command_wrapper)

    with pytest.raises(RuntimeError, match="orbit camera"):
        wrappers.JoystickPlayControlWrapper(keyboard_wrapper, cfg)
    assert wrappers_module.app.listeners == []


def test_joystick_camera_listener_updates_on_every_jittered_60hz_frame(wrappers_module, monkeypatch):
    wrappers = wrappers_module.module
    install_clock(monkeypatch, wrappers, [10.0, 10.0165, 10.0335, 10.0500, 10.0505])
    camera_updates = []
    env = CommandDummyEnv(wrappers_module.sim)
    env.viewer = types.SimpleNamespace(
        camera_mode="orbit", apply_orbit_camera_delta=lambda **kwargs: camera_updates.append(kwargs)
    )
    camera_cfg = types.SimpleNamespace(
        orbit_yaw_axis="right-x",
        orbit_pitch_axis="right-y",
        zoom_hat_axis="y",
        orbit_rate=1.5,
        zoom_rate=1.5,
        deadzone=0.1,
        is_yaw_inverted=False,
        is_pitch_inverted=False,
    )
    cfg = types.SimpleNamespace(
        command_term_name="base_velocity",
        command_mappings={},
        camera_control=camera_cfg,
        reset_button="cross",
        pause_button="square",
        single_step_button="triangle",
        joystick_naming_convention="Playstation 5",
        fallback_input_map=None,
    )
    command_wrapper = wrappers.JoystickCommandControlWrapper(env, cfg)
    keyboard_wrapper = wrappers.KeyBoardListenerWrapper(command_wrapper)
    wrapper = wrappers.JoystickPlayControlWrapper(keyboard_wrapper, cfg)

    for _ in range(4):
        wrapper.step(0)

    # Frames slightly under 1/60 s apart are applied; a back-to-back redraw is skipped.
    assert [update["dt"] for update in camera_updates] == pytest.approx([0.0165, 0.017, 0.0165])

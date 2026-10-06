import importlib.util
import sys
import types
from pathlib import Path

import gymnasium as gym
import pytest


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

    def done(self):
        return self.closed

    def executeOneStepWithGraphics(self, timer):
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


@pytest.fixture()
def wrappers_module(monkeypatch):
    sim = FakeSimulation()
    app = FakeApplication()
    binds = []

    class HighAccuracyTimer:
        def __init__(self, enabled):
            self.enabled = enabled

    agx_module = _make_module("agx", HighAccuracyTimer=HighAccuracyTimer)

    environment_module = _make_module(
        "agxPythonModules.utils.environment",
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

    command_control_cfg_module = _make_module(
        "agxcave.agxenvs.ui.command_control_cfg",
        KeyboardCommandControlCfg=KeyboardCommandControlCfg,
    )

    class StepContext:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    scene_decorator_module = _make_module("agxcave.agxenvs.scene.scene_decorator", StepContext=StepContext)

    parent_modules = [
        "agxPythonModules",
        "agxPythonModules.utils",
        "agxcave.agxenvs",
        "agxcave.agxenvs.sim",
        "agxcave.agxenvs.ui",
        "agxcave.agxenvs.scene",
    ]
    for module_name in parent_modules:
        parent_module = types.ModuleType(module_name)
        parent_module.__path__ = []
        monkeypatch.setitem(sys.modules, module_name, parent_module)

    monkeypatch.setitem(sys.modules, "agx", agx_module)
    monkeypatch.setitem(sys.modules, "agxPythonModules.utils.environment", environment_module)
    monkeypatch.setitem(sys.modules, "agxPythonModules.utils.callbacks", callback_module)
    monkeypatch.setitem(sys.modules, "agxcave.agxenvs.sim.simulation_context", sim_context_module)
    monkeypatch.setitem(sys.modules, "agxcave.agxenvs.ui.command_control_cfg", command_control_cfg_module)
    monkeypatch.setitem(sys.modules, "agxcave.agxenvs.scene.scene_decorator", scene_decorator_module)

    module_name = "_agxcave_test_sb3_wrappers"
    monkeypatch.delitem(sys.modules, module_name, raising=False)
    wrappers_path = Path(__file__).resolve().parents[1] / "agxcave" / "agxrl" / "sb3" / "wrappers.py"
    spec = importlib.util.spec_from_file_location(module_name, wrappers_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)

    return types.SimpleNamespace(module=module, sim=sim, app=app, binds=binds)


def install_clock(monkeypatch, wrappers, monotonic_values):
    values = iter(monotonic_values)
    sleeps = []

    def monotonic():
        return next(values)

    monkeypatch.setattr(wrappers, "time", types.SimpleNamespace(monotonic=monotonic, sleep=sleeps.append))
    return sleeps


def test_realtime_wrapper_sleeps_until_wall_clock_matches_simulation_time(wrappers_module, monkeypatch):
    wrappers = wrappers_module.module
    sleeps = install_clock(monkeypatch, wrappers, [99.0, 100.0, 100.0, 100.02, 100.1])

    env = wrappers.RealtimeWrapper(DummyEnv(wrappers_module.sim))
    env.reset()
    env.step(0)
    env.step(0)

    assert sleeps == pytest.approx([0.055])


def test_realtime_wrapper_resets_reference_when_simulation_does_not_advance(wrappers_module, monkeypatch):
    wrappers = wrappers_module.module
    sleeps = install_clock(monkeypatch, wrappers, [10.0, 20.0, 20.0, 50.0, 50.0, 50.02, 50.1])

    base_env = DummyEnv(wrappers_module.sim, advances=False)
    env = wrappers.RealtimeWrapper(base_env)
    env.reset()
    env.step(0)

    base_env.advances = True
    env.step(0)
    env.step(0)

    assert sleeps == pytest.approx([0.055])


def test_keyboard_listener_wrapper_does_not_use_wall_clock(wrappers_module, monkeypatch):
    wrappers = wrappers_module.module

    def fail_monotonic():
        raise AssertionError("KeyBoardListenerWrapper should not read wall-clock time")

    monkeypatch.setattr(wrappers, "time", types.SimpleNamespace(monotonic=fail_monotonic, sleep=lambda _: None))

    env = DummyEnv(wrappers_module.sim)
    wrapper = wrappers.KeyBoardListenerWrapper(env)
    obs, reward, done, truncated, info = wrapper.step(0)

    assert len(wrappers_module.binds) == 3
    assert obs == 1
    assert reward == 1.0
    assert done is False
    assert truncated is False
    assert info == {}
    assert not hasattr(wrapper, "_init_wall_clock_time")
    assert not hasattr(wrapper, "_dt")


def test_optional_realtime_wrapper_uses_realtime_by_default(wrappers_module, monkeypatch):
    wrappers = wrappers_module.module
    install_clock(monkeypatch, wrappers, [1.0])

    base_env = DummyEnv(wrappers_module.sim)
    env = wrappers.optional_realtime_wrapper(base_env)

    assert isinstance(env, wrappers.RealtimeWrapper)
    assert env.env is base_env


def test_optional_realtime_wrapper_can_disable_realtime(wrappers_module, monkeypatch):
    wrappers = wrappers_module.module

    def fail_monotonic():
        raise AssertionError("RealtimeWrapper should not be created when real_time is disabled")

    monkeypatch.setattr(wrappers, "time", types.SimpleNamespace(monotonic=fail_monotonic, sleep=lambda _: None))

    base_env = DummyEnv(wrappers_module.sim)
    env = wrappers.optional_realtime_wrapper(base_env, real_time=False)

    assert env is base_env

import gc
import importlib.util
import sys
import types
import weakref
from pathlib import Path
from typing import cast

import gymnasium as gym
import numpy as np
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
        self.cfg = types.SimpleNamespace(sim=types.SimpleNamespace(render_interval=0))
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


def test_selected_observation_groups(wrappers_module):
    class SelectedEnv(gym.Env):
        action_space = gym.spaces.Discrete(1)
        observation_space = gym.spaces.Dict(
            {
                "state": gym.spaces.Box(-1, 1, (2,), dtype=np.float32),
                "images": gym.spaces.Dict({"front": gym.spaces.Box(0, 1, (3, 40, 40), dtype=np.float32)}),
            }
        )

        def reset(self, *, seed=None, options=None):
            return {"state": torch.zeros(1, 2), "images": {"front": torch.ones(3, 40, 40)}}, {}

        def step(self, action):
            return self.reset()[0], 0.0, False, True, {}

    from stable_baselines3.common.vec_env import DummyVecEnv

    vec = DummyVecEnv(
        [lambda: wrappers_module.module.EpisodeStatsWrapper(SelectedEnv(), obs_groups={"policy": ["state", "images"]})]
    )
    obs = cast(dict[str, np.ndarray], vec.reset())
    assert set(obs) == {"state", "images__front"}
    assert vec.observation_space.contains({k: v[0] for k, v in obs.items()})
    from stable_baselines3 import PPO
    from stable_baselines3.common.torch_layers import CombinedExtractor, NatureCNN

    model = PPO("MultiInputPolicy", vec, n_steps=2, batch_size=2, policy_kwargs={"normalize_images": False})
    extractor = cast(CombinedExtractor, model.policy.features_extractor)
    assert isinstance(extractor.extractors["images__front"], NatureCNN)
    model.predict(obs)
    _, _, _, info = vec.step(np.array([0]))
    assert vec.observation_space.contains(info[0]["terminal_observation"])
    vec.close()
    env = wrappers_module.module.EpisodeStatsWrapper(SelectedEnv(), obs_groups={"policy": ["state"]})
    assert isinstance(env.observation_space, gym.spaces.Box)
    assert env.observation_space.contains(env.reset()[0])
    env.close()


def test_batched_term_spaces_are_unbatched_without_squeezing_images(wrappers_module):
    class TermEnv(gym.Env):
        action_space = gym.spaces.Discrete(1)
        observation_space = gym.spaces.Dict(
            {
                "policy": gym.spaces.Dict(
                    {
                        "pair": gym.spaces.Box(
                            np.array([[-2, -1]], dtype=np.float32), np.array([[2, 3]], dtype=np.float32)
                        ),
                        "single": gym.spaces.Box(-1, 1, (1, 1), dtype=np.float32),
                        "depth": gym.spaces.Box(0, 1, (1, 40, 40), dtype=np.float32),
                    }
                ),
                "critic": gym.spaces.Box(-1, 1, (1,), dtype=np.float32),
            }
        )

        def reset(self, *, seed=None, options=None):
            return {
                "policy": {
                    "pair": torch.tensor([[1.0, 2.0]]),
                    "single": torch.tensor([[0.5]]),
                    "depth": torch.ones(1, 40, 40),
                },
                "critic": torch.tensor([0.0]),
            }, {}

    env = wrappers_module.module.EpisodeStatsWrapper(TermEnv())
    obs, _ = env.reset()
    assert env.observation_space["policy__pair"].shape == (2,)
    np.testing.assert_array_equal(env.observation_space["policy__pair"].low, [-2, -1])
    assert env.observation_space["policy__single"].shape == (1,)
    assert env.observation_space["policy__depth"].shape == (1, 40, 40)
    assert set(obs) == {"policy__pair", "policy__single", "policy__depth"}
    assert env.observation_space.contains(obs)
    env.close()


@pytest.mark.parametrize("mapping", [{}, {"policy": []}, {"policy": ["x", "x"]}, {"policy": "x"}])
def test_invalid_observation_mapping(wrappers_module, mapping):
    with pytest.raises(ValueError):
        wrappers_module.module.resolve_obs_groups(mapping)


def test_observation_group_key_collision_and_missing_group(wrappers_module):
    class CollisionEnv(gym.Env):
        action_space = gym.spaces.Discrete(1)
        observation_space = gym.spaces.Dict(
            {
                "images": gym.spaces.Dict({"front": gym.spaces.Box(0, 1, (3, 40, 40))}),
                "images__front": gym.spaces.Box(-1, 1, (2,)),
            }
        )

    with pytest.raises(ValueError, match="colliding"):
        wrappers_module.module.EpisodeStatsWrapper(CollisionEnv(), obs_groups={"policy": ["images", "images__front"]})
    with pytest.raises(ValueError, match="not found"):
        wrappers_module.module.EpisodeStatsWrapper(CollisionEnv(), obs_groups={"policy": ["missing"]})


@pytest.mark.parametrize("algorithm", ["PPO", "SAC"])
def test_multi_input_policy_trains_with_image_and_vector(wrappers_module, algorithm):
    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.torch_layers import CombinedExtractor, NatureCNN
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    class PolicyEnv(gym.Env):
        action_space = gym.spaces.Box(-1, 1, (1,), dtype=np.float32)
        observation_space = gym.spaces.Dict(
            {
                "policy": gym.spaces.Dict(
                    {
                        "state": gym.spaces.Box(-np.inf, np.inf, (2,), dtype=np.float32),
                        "camera": gym.spaces.Box(0, 1, (3, 40, 40), dtype=np.float32),
                    }
                )
            }
        )

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return {"policy": {"state": torch.zeros(1, 2), "camera": torch.ones(3, 40, 40)}}, {}

        def step(self, action):
            obs, _ = self.reset()
            return obs, 0.0, False, True, {}

    vec = DummyVecEnv([lambda: wrappers_module.module.EpisodeStatsWrapper(Monitor(PolicyEnv()))])
    vec = VecNormalize(vec, norm_obs_keys=["policy__state"], norm_reward=False)
    if algorithm == "PPO":
        model = PPO(
            "MultiInputPolicy",
            vec,
            policy_kwargs={"normalize_images": False},
            device="cpu",
            n_steps=2,
            batch_size=2,
            n_epochs=1,
        )
        extractor = cast(CombinedExtractor, model.policy.features_extractor)
        model.learn(total_timesteps=2)
    else:
        sac = SAC(
            "MultiInputPolicy",
            vec,
            policy_kwargs={"normalize_images": False},
            device="cpu",
            learning_starts=0,
            buffer_size=10,
            batch_size=2,
        )
        extractor = cast(CombinedExtractor, sac.policy.actor.features_extractor)
        sac.learn(total_timesteps=2)
    assert isinstance(extractor.extractors["policy__camera"], NatureCNN)
    assert cast(dict[str, np.ndarray], vec.reset())["policy__camera"].max() == 1.0
    vec.close()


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
    monkeypatch.setitem(sys.modules, "agxOSG", agx_osg_module)
    monkeypatch.setitem(sys.modules, "agxPythonModules.utils.environment", environment_module)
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

    assert len(wrappers_module.binds) == 3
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
    wrappers_module.app.render_frame()
    wrappers_module.app.render_frame()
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

    wrappers_module.app.render_frame()
    assert len(camera_updates) == 1

    wrapper.close()
    wrappers_module.app.render_frame()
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
    wrappers.JoystickPlayControlWrapper(keyboard_wrapper, cfg)

    for _ in range(4):
        wrappers_module.app.render_frame()

    # Frames slightly under 1/60 s apart are applied; a back-to-back redraw is skipped.
    assert [update["dt"] for update in camera_updates] == pytest.approx([0.0165, 0.017, 0.0165])


@pytest.mark.parametrize("dtype", [np.float32, np.uint8])
def test_raw_image_space_and_values_preserve_dtype(wrappers_module, dtype):
    value = 127.5 if dtype == np.float32 else 127

    class ImageEnv(gym.Env):
        action_space = gym.spaces.Discrete(1)
        observation_space = gym.spaces.Dict(
            {"policy": gym.spaces.Dict({"rgb": gym.spaces.Box(0, 255, (3, 40, 40), dtype=dtype)})}
        )

        def reset(self, *, seed=None, options=None):
            return {"policy": {"rgb": np.full((3, 40, 40), value, dtype=dtype)}}, {}

        def step(self, action):
            return self.reset()[0], 0.0, False, False, {}

    env = wrappers_module.module.EpisodeStatsWrapper(ImageEnv())
    for obs in (env.reset()[0], env.step(0)[0]):
        assert env.observation_space.contains(obs)
        assert env.observation_space["policy__rgb"].dtype == dtype
        assert obs["policy__rgb"].dtype == dtype
        assert np.all(obs["policy__rgb"] == value)
    env.close()


def test_rejects_unbounded_and_mixed_images():
    from agxcave.cli.train_impl import _configure_observation_policy

    float_rgb = gym.spaces.Dict({"policy__rgb": gym.spaces.Box(0, 255, (3, 40, 40), dtype=np.float32)})
    with pytest.raises(ValueError, match=r"uint8 bounds \[0, 255\]"):
        _configure_observation_policy(
            {"policy": "MultiInputPolicy"}, types.SimpleNamespace(observation_space=float_rgb)
        )

    spaces: dict[str, gym.Space] = {"depth": gym.spaces.Box(-np.inf, np.inf, (1, 40, 40), dtype=np.float32)}
    with pytest.raises(ValueError, match="Image observation 'depth'.*float bounds"):
        _configure_observation_policy(
            {"policy": "MultiInputPolicy"}, types.SimpleNamespace(observation_space=gym.spaces.Dict(spaces))
        )
    spaces = {
        "rgb": gym.spaces.Box(0, 255, (3, 40, 40), dtype=np.uint8),
        "depth": gym.spaces.Box(-1, 1, (1, 40, 40), dtype=np.float32),
    }
    with pytest.raises(ValueError, match="both uint8 and float"):
        _configure_observation_policy(
            {"policy": "MultiInputPolicy"}, types.SimpleNamespace(observation_space=gym.spaces.Dict(spaces))
        )


@pytest.mark.parametrize("dtype,channels", [(np.float32, 1), (np.float32, 3), (np.uint8, 3)])
def test_single_image_policy_train_save_load(wrappers_module, tmp_path, dtype, channels):
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    high = 255 if dtype == np.uint8 else 1

    class ImageEnv(gym.Env):
        action_space = gym.spaces.Discrete(2)
        observation_space = gym.spaces.Dict(
            {"images": gym.spaces.Dict({"camera": gym.spaces.Box(0, high, (channels, 40, 40), dtype=dtype)})}
        )

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return {"images": {"camera": np.full((channels, 40, 40), high, dtype=dtype)}}, {}

        def step(self, action):
            return self.reset()[0], 0.0, False, True, {}

    vec = DummyVecEnv(
        [
            lambda: wrappers_module.module.EpisodeStatsWrapper(
                Monitor(ImageEnv()), obs_groups={"policy": ["images"]}, policy="CnnPolicy"
            )
        ]
    )
    vec = VecNormalize(vec, norm_obs=False, norm_reward=False)
    obs = cast(np.ndarray, vec.reset())
    assert vec.observation_space.contains(obs[0])
    assert obs.dtype == dtype and np.all(obs == high)
    model = PPO(
        "CnnPolicy",
        env=vec,
        n_steps=2,
        batch_size=2,
        n_epochs=1,
        device="cpu",
        policy_kwargs={"normalize_images": dtype == np.uint8},
    )
    model.learn(total_timesteps=2)
    path = tmp_path / "model"
    model.save(path)
    loaded = PPO.load(path, env=vec, device="cpu")
    loaded.predict(vec.reset())
    loaded.learn(total_timesteps=2)
    _, _, _, info = vec.step(np.array([0]))
    assert vec.observation_space.contains(info[0]["terminal_observation"])
    assert np.all(info[0]["terminal_observation"] == high)
    vec.close()


def test_single_input_group_contract(wrappers_module):
    class Env(gym.Env):
        action_space = gym.spaces.Discrete(1)
        observation_space = gym.spaces.Dict(
            {
                "state": gym.spaces.Dict({"position": gym.spaces.Box(-1, 1, (1, 2), dtype=np.float32)}),
                "images": gym.spaces.Dict(
                    {"front": gym.spaces.Box(0, 1, (3, 40, 40)), "back": gym.spaces.Box(0, 1, (3, 40, 40))}
                ),
            }
        )

        def reset(self, *, seed=None, options=None):
            return {"state": {"position": np.array([[0.2, 0.3]], dtype=np.float32)}}, {}

    env = wrappers_module.module.EpisodeStatsWrapper(Env(), obs_groups={"policy": ["state"]}, policy="MlpPolicy")
    assert env.observation_space.shape == (2,)
    assert env.observation_space.contains(env.reset()[0])
    multi = wrappers_module.module.EpisodeStatsWrapper(
        Env(), obs_groups={"policy": ["state"]}, policy="MultiInputPolicy"
    )
    assert isinstance(multi.observation_space, gym.spaces.Dict)
    assert multi.observation_space.contains(multi.reset()[0])
    with pytest.raises(ValueError, match="exactly one term"):
        wrappers_module.module.EpisodeStatsWrapper(Env(), obs_groups={"policy": ["images"]}, policy="CnnPolicy")
    with pytest.raises(ValueError, match="exactly one observation group"):
        wrappers_module.module.EpisodeStatsWrapper(
            Env(), obs_groups={"policy": ["state", "images"]}, policy="MlpPolicy"
        )


def test_cnn_rejects_incompatible_spaces():
    from agxcave.cli.train_impl import _configure_observation_policy

    for space in (gym.spaces.Box(-1, 1, (4,)), gym.spaces.Box(0, 255, (3, 40, 40), dtype=np.float32)):
        with pytest.raises(ValueError):
            _configure_observation_policy({"policy": "CnnPolicy"}, types.SimpleNamespace(observation_space=space))


class PacingClock:
    """Advance deterministically through sleeps, render work and the final spin."""

    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def perf_counter(self):
        self.now += 0.000001
        return self.now

    def sleep(self, duration):
        assert duration > 0
        self.sleeps.append(duration)
        self.now += duration


def test_realtime_wait_renders_periodically_without_extra_physics(wrappers_module, monkeypatch):
    wrappers = wrappers_module.realtime
    clock = PacingClock()
    monkeypatch.setattr(wrappers, "time", clock)
    base_env = DummyEnv(wrappers_module.sim)
    base_env.cfg.sim.render_interval = 1
    frames = []

    def render():
        frames.append((clock.now, base_env.sim.timestamp, base_env.step_count))

    monkeypatch.setattr(base_env, "render", render)
    env = wrappers.RealtimeWrapper(gym.Wrapper(base_env), real_time_factor=0.1)
    env.reset()
    env.step(0)
    env.step(0)

    assert 50 <= len(frames) <= 60
    assert all(timestamp == pytest.approx(0.1) and steps == 1 for _, timestamp, steps in frames)
    assert all(second[0] - first[0] >= 1 / 60 for first, second in zip(frames, frames[1:]))
    assert base_env.step_count == 2
    assert base_env.sim.timestamp == pytest.approx(0.2)
    assert clock.now == pytest.approx(1.0, abs=0.0001)
    assert max(env._sleep_overshoots) < 0.00001


@pytest.mark.parametrize("render_interval, duration", [(0, 1.0), (1, 0.005)])
def test_realtime_wait_skips_rendering_without_graphics_or_for_short_waits(
    wrappers_module, monkeypatch, render_interval, duration
):
    wrappers = wrappers_module.realtime
    clock = PacingClock()
    monkeypatch.setattr(wrappers, "time", clock)
    base_env = DummyEnv(wrappers_module.sim)
    base_env.cfg.sim.render_interval = render_interval
    monkeypatch.setattr(base_env, "render", lambda: pytest.fail("Unexpected rendering during wait"))
    env = wrappers.RealtimeWrapper(base_env)
    target = clock.now + duration
    env._wait_until(target, 0.001)
    assert clock.now == pytest.approx(target, abs=0.00001)
    assert len(clock.sleeps) == 1
    assert base_env.step_count == 0


def test_realtime_wait_counts_render_cost_toward_deadline(wrappers_module, monkeypatch):
    wrappers = wrappers_module.realtime
    clock = PacingClock()
    monkeypatch.setattr(wrappers, "time", clock)
    base_env = DummyEnv(wrappers_module.sim)
    base_env.cfg.sim.render_interval = 1
    frames = []

    def render():
        frames.append(clock.now)
        clock.now += 0.2

    monkeypatch.setattr(base_env, "render", render)
    env = wrappers.RealtimeWrapper(base_env)
    env._wait_until(clock.now + 0.05, 0.001)

    assert len(frames) == 1
    assert len(clock.sleeps) == 1  # The rendered frame already exceeded the pacing deadline.
    assert clock.now == pytest.approx(frames[0] + 0.2, abs=0.00001)
    assert base_env.step_count == 0
    assert max(env._sleep_overshoots) < 0.00001


def test_realtime_wait_does_not_render_if_already_behind(wrappers_module, monkeypatch):
    wrappers = wrappers_module.realtime
    clock = PacingClock()
    monkeypatch.setattr(wrappers, "time", clock)
    base_env = DummyEnv(wrappers_module.sim)
    base_env.cfg.sim.render_interval = 1
    monkeypatch.setattr(base_env, "render", lambda: pytest.fail("Unexpected rendering while behind schedule"))
    env = wrappers.RealtimeWrapper(base_env)
    assert env._wait_until(clock.now - 1, 0.001) < 0
    assert clock.sleeps == []

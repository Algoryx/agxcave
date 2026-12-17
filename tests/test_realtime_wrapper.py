"""Tests for shared real-time pacing, independent of the learning framework."""

import importlib.util
import sys
import types
from pathlib import Path

import gymnasium as gym
import pytest


class FakeSimulation:
    def __init__(self):
        self.timestamp = 0.0
        self.dt = 0.1

    def getTimeStamp(self):
        return self.timestamp

    def getTimeStep(self):
        return self.dt


class DummyEnv(gym.Env):
    action_space = gym.spaces.Discrete(1)
    observation_space = gym.spaces.Discrete(10)

    def __init__(self, sim: FakeSimulation, advances: bool = True):
        super().__init__()
        self.sim = sim
        self.cfg = types.SimpleNamespace(sim=types.SimpleNamespace(render_interval=0))
        self.viewer = object()
        self._sim_ctx = types.SimpleNamespace(render=lambda *, viewer: None)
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

    def render(self):
        pytest.fail("Realtime pacing must render the simulation context directly")


def install_clock(monkeypatch, wrappers, clock_values):
    values = iter(clock_values)
    sleeps = []

    def perf_counter():
        return next(values)

    monkeypatch.setattr(
        wrappers, "time", types.SimpleNamespace(perf_counter=perf_counter, monotonic=perf_counter, sleep=sleeps.append)
    )
    return sleeps


@pytest.fixture()
def realtime_module(monkeypatch):
    sim = FakeSimulation()
    for name in ("agxPythonModules", "agxPythonModules.agxRender"):
        parent = types.ModuleType(name)
        parent.__path__ = []
        monkeypatch.setitem(sys.modules, name, parent)

    environment = types.ModuleType("agxPythonModules.agxRender.environment")
    environment.__dict__["simulation"] = lambda: sim
    monkeypatch.setitem(sys.modules, environment.__name__, environment)

    module_name = "_agxcave_test_realtime"
    path = Path(__file__).resolve().parents[1] / "agxcave" / "agxenvs" / "realtime_wrapper.py"
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)
    return types.SimpleNamespace(module=module, sim=sim)


def test_realtime_wrapper_sleeps_until_wall_clock_matches_simulation_time(realtime_module, monkeypatch):
    wrappers = realtime_module.module
    sleeps = install_clock(monkeypatch, wrappers, [99.0, 100.0, 100.0, 100.02, 100.02, 100.099, 100.1])

    env = wrappers.RealtimeWrapper(DummyEnv(realtime_module.sim))
    env.reset()
    env.step(0)
    env.step(0)

    assert sleeps == pytest.approx([0.079])


@pytest.mark.parametrize(("factor", "expected_sleep"), [(0.5, 0.179), (2.0, 0.029)])
def test_realtime_wrapper_scales_simulation_time(realtime_module, monkeypatch, factor, expected_sleep):
    wrappers = realtime_module.module
    target = 100.0 + 0.1 / factor
    sleeps = install_clock(monkeypatch, wrappers, [99.0, 100.0, 100.0, 100.02, 100.02, target - 0.001, target])
    env = wrappers.RealtimeWrapper(DummyEnv(realtime_module.sim), real_time_factor=factor)
    env.reset()
    env.step(0)
    env.step(0)
    assert sleeps == pytest.approx([expected_sleep])


def test_realtime_wrapper_limits_spin_wait_at_slow_speeds(realtime_module, monkeypatch):
    wrappers = realtime_module.module
    sleeps = install_clock(monkeypatch, wrappers, [0.0, 0.0, 0.0, 0.0, 0.0, 99.99, 99.9995, 100.0])
    env = wrappers.RealtimeWrapper(DummyEnv(realtime_module.sim), real_time_factor=0.001)
    env._sleep_overshoots.append(0.1)

    env.reset()
    env.step(0)
    env.step(0)

    assert sleeps == pytest.approx([99.99])


@pytest.mark.parametrize("factor", [0, -1, float("nan"), float("inf")])
def test_realtime_wrapper_rejects_invalid_factor(realtime_module, factor):
    with pytest.raises(ValueError, match="real_time_factor"):
        realtime_module.module.RealtimeWrapper(DummyEnv(realtime_module.sim), real_time_factor=factor)


def test_realtime_wrapper_resets_reference_when_simulation_does_not_advance(realtime_module, monkeypatch):
    wrappers = realtime_module.module
    sleeps = install_clock(monkeypatch, wrappers, [10.0, 20.0, 20.0, 50.0, 50.0, 50.02, 50.02, 50.099, 50.1])

    base_env = DummyEnv(realtime_module.sim, advances=False)
    env = wrappers.RealtimeWrapper(base_env)
    env.reset()
    env.step(0)

    base_env.advances = True
    env.step(0)
    env.step(0)

    assert sleeps == pytest.approx([0.079])


def test_realtime_guard_adapts_and_bounds_overshoot(realtime_module, monkeypatch):
    wrappers = realtime_module.module
    install_clock(monkeypatch, wrappers, [0.0])
    env = wrappers.RealtimeWrapper(DummyEnv(realtime_module.sim))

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


def test_realtime_guard_records_oversleep_but_not_spin_only_wait(realtime_module, monkeypatch):
    wrappers = realtime_module.module
    sleeps = install_clock(monkeypatch, wrappers, [0.0, 0.0, 0.0, 0.092, 0.1, 0.9995, 1.0])
    env = wrappers.RealtimeWrapper(DummyEnv(realtime_module.sim))

    env._wait_until(0.1, 0.01)
    assert sleeps == pytest.approx([0.09])
    assert list(env._sleep_overshoots) == pytest.approx([0.002])
    env._wait_until(1.0, 0.01)
    assert len(env._sleep_overshoots) == 1


def test_realtime_guard_preserves_recent_samples_on_reset(realtime_module, monkeypatch):
    wrappers = realtime_module.module
    install_clock(monkeypatch, wrappers, [0.0, 0.0])
    env = wrappers.RealtimeWrapper(DummyEnv(realtime_module.sim))
    env._sleep_overshoots.extend(range(130))

    env.reset()

    assert len(env._sleep_overshoots) == 128
    assert env._sleep_overshoots[0] == 2


def test_optional_realtime_wrapper_uses_realtime_by_default(realtime_module, monkeypatch):
    wrappers = realtime_module.module
    install_clock(monkeypatch, wrappers, [1.0])

    base_env = DummyEnv(realtime_module.sim)
    env = wrappers.optional_realtime_wrapper(base_env)

    assert isinstance(env, wrappers.RealtimeWrapper)
    assert env.env is base_env


def test_optional_realtime_wrapper_can_disable_realtime(realtime_module, monkeypatch):
    wrappers = realtime_module.module

    def fail_perf_counter():
        raise AssertionError("RealtimeWrapper should not be created when real_time is disabled")

    monkeypatch.setattr(wrappers, "time", types.SimpleNamespace(perf_counter=fail_perf_counter, sleep=lambda _: None))

    base_env = DummyEnv(realtime_module.sim)
    env = wrappers.optional_realtime_wrapper(base_env, real_time=False)

    assert env is base_env


class PacingClock:
    """Advance deterministically through sleeps, render work and the final spin."""

    def __init__(self, sleep_overshoot=0.0):
        self.now = 0.0
        self.sleeps = []
        self.sleep_overshoot = sleep_overshoot

    def perf_counter(self):
        self.now += 0.000001
        return self.now

    def sleep(self, duration):
        assert duration > 0
        self.sleeps.append(duration)
        self.now += duration + self.sleep_overshoot


@pytest.mark.parametrize("render_cost, expected_frames", [(0.0, 59), (0.005, 59), (1 / 45, 45), (1 / 20, 20)])
@pytest.mark.parametrize("sleep_overshoot", [0.0, 0.0001])
def test_realtime_wait_renders_periodically_without_extra_physics(
    realtime_module, monkeypatch, render_cost, expected_frames, sleep_overshoot
):
    wrappers = realtime_module.module
    clock = PacingClock(sleep_overshoot=sleep_overshoot)
    monkeypatch.setattr(wrappers, "time", clock)
    base_env = DummyEnv(realtime_module.sim)
    base_env.cfg.sim.render_interval = 1
    frames = []

    def render(*, viewer):
        assert viewer is base_env.viewer
        frames.append((clock.now, base_env.sim.timestamp, base_env.step_count))
        clock.now += render_cost

    monkeypatch.setattr(base_env._sim_ctx, "render", render)
    env = wrappers.RealtimeWrapper(gym.Wrapper(base_env), real_time_factor=0.1)
    env.reset()
    env.step(0)
    env.step(0)

    assert len(frames) == expected_frames
    intervals = [second[0] - first[0] for first, second in zip(frames, frames[1:])]
    expected_interval = max(1 / 60 + sleep_overshoot, render_cost)
    assert intervals == pytest.approx([expected_interval] * (len(frames) - 1), abs=0.00001)
    assert all(timestamp == pytest.approx(0.1) and steps == 1 for _, timestamp, steps in frames)
    assert base_env.step_count == 2
    assert base_env.sim.timestamp == pytest.approx(0.2)
    target = env._init_wall_clock_time + 1.0
    assert target <= clock.now <= target + render_cost + 0.00001
    assert max(env._sleep_overshoots) == pytest.approx(sleep_overshoot, abs=0.00001)
    if render_cost > 1 / 60:
        assert len(clock.sleeps) == 1  # Only wait for the first frame; slow renders need no extra delay.


@pytest.mark.parametrize("stall_source, expected_frames", [("render", 7), ("sleep", 6), ("between_waits", 7)])
def test_realtime_wait_skips_missed_render_deadlines(realtime_module, monkeypatch, stall_source, expected_frames):
    wrappers = realtime_module.module
    clock = PacingClock(sleep_overshoot=0.04 if stall_source == "sleep" else 0.0)
    monkeypatch.setattr(wrappers, "time", clock)
    base_env = DummyEnv(realtime_module.sim)
    base_env.cfg.sim.render_interval = 1
    env = wrappers.RealtimeWrapper(base_env)
    reference = env._init_wall_clock_time
    frames = []

    def render(*, viewer):
        frames.append(clock.now - reference)
        if len(frames) == 1:
            if stall_source == "render":
                clock.now += 0.04
            clock.sleep_overshoot = 0.0

    monkeypatch.setattr(base_env._sim_ctx, "render", render)
    if stall_source == "between_waits":
        env._wait_until(reference + 0.005, 0.001)
        clock.now = reference + 0.04
        first_frame = 0.04
    else:
        first_frame = 1 / 60 + (0.04 if stall_source == "sleep" else 0.0)

    env._wait_until(reference + 0.15, 0.001)

    # A slow render permits an immediate next frame; wakeup/step delays must not cause catch-up bursts.
    assert len(frames) == expected_frames
    assert frames[0] == pytest.approx(first_frame, abs=0.00001)
    first_interval = 0.04 if stall_source == "render" else 1 / 60
    intervals = [second - first for first, second in zip(frames, frames[1:])]
    assert intervals == pytest.approx([first_interval] + [1 / 60] * (len(frames) - 2), abs=0.00001)
    assert clock.now == pytest.approx(reference + 0.15, abs=0.00001)
    assert base_env.step_count == 0


@pytest.mark.parametrize("render_interval, duration", [(0, 1.0), (1, 0.005)])
def test_realtime_wait_skips_rendering_without_graphics_or_for_short_waits(
    realtime_module, monkeypatch, render_interval, duration
):
    wrappers = realtime_module.module
    clock = PacingClock()
    monkeypatch.setattr(wrappers, "time", clock)
    base_env = DummyEnv(realtime_module.sim)
    base_env.cfg.sim.render_interval = render_interval
    monkeypatch.setattr(base_env._sim_ctx, "render", lambda *, viewer: pytest.fail("Unexpected rendering during wait"))
    env = wrappers.RealtimeWrapper(base_env)
    target = clock.now + duration
    env._wait_until(target, 0.001)
    assert clock.now == pytest.approx(target, abs=0.00001)
    assert len(clock.sleeps) == 1
    assert base_env.step_count == 0


def test_realtime_wait_counts_render_cost_toward_deadline(realtime_module, monkeypatch):
    wrappers = realtime_module.module
    clock = PacingClock()
    monkeypatch.setattr(wrappers, "time", clock)
    base_env = DummyEnv(realtime_module.sim)
    base_env.cfg.sim.render_interval = 1
    frames = []

    def render(*, viewer):
        frames.append(clock.now)
        clock.now += 0.2

    monkeypatch.setattr(base_env._sim_ctx, "render", render)
    env = wrappers.RealtimeWrapper(base_env)
    env._wait_until(clock.now + 0.05, 0.001)

    assert len(frames) == 1
    assert len(clock.sleeps) == 1  # The rendered frame already exceeded the pacing deadline.
    assert clock.now == pytest.approx(frames[0] + 0.2, abs=0.00001)
    assert base_env.step_count == 0
    assert max(env._sleep_overshoots) < 0.00001


def test_realtime_wait_does_not_render_if_already_behind(realtime_module, monkeypatch):
    wrappers = realtime_module.module
    clock = PacingClock()
    monkeypatch.setattr(wrappers, "time", clock)
    base_env = DummyEnv(realtime_module.sim)
    base_env.cfg.sim.render_interval = 1
    monkeypatch.setattr(
        base_env._sim_ctx, "render", lambda *, viewer: pytest.fail("Unexpected rendering while behind schedule")
    )
    env = wrappers.RealtimeWrapper(base_env)
    assert env._wait_until(clock.now - 1, 0.001) < 0
    assert clock.sleeps == []

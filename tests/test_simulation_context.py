from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import cast

import gymnasium as gym
import pytest
from gymnasium.envs.registration import EnvSpec
from hydra.core.config_store import ConfigStore

try:
    import agx
    import agxSDK
    import agxcave.agxenvs.sim.simulation_context as simulation_context_module
    from agxcave.agxenvs import ManagerBasedEnvCfg
    from agxcave.agxenvs.sim import SimulationCfg, SimulationContext
    from agxcave.agxenvs.utils.hydra_utils import hydra_task_config
except Exception:
    pytest.skip(
        "AGX Dynamics bindings are required to import SimulationContext.",
        allow_module_level=True,
    )


def _start_viewer(monkeypatch):
    init_simulation_calls = []

    class App:
        def init(self, _parser):
            pass

        def setAutoStepping(self, _enabled):
            pass

        def initSimulation(self, simulation, initialize_graphics):
            init_simulation_calls.append((simulation, initialize_graphics))

        def getSceneRoot(self):
            return "internal-root"

        def getScene(self):
            return "active-scene"

    app = App()
    monkeypatch.setattr(simulation_context_module.agxIO, "ArgumentParser", lambda args: tuple(args))
    monkeypatch.setattr(simulation_context_module.agxOSG, "ExampleApplication", lambda: app)
    monkeypatch.setattr(simulation_context_module.agx, "HighAccuracyTimer", lambda enabled: enabled)

    context = SimulationContext.__new__(SimulationContext)
    context._sim = cast(agxSDK.Simulation, SimpleNamespace())

    result = context._start_viewer([])

    return context, app, init_simulation_calls, result


def test_start_viewer_initializes_simulation_graphics(monkeypatch):
    context, app, init_simulation_calls, result = _start_viewer(monkeypatch)
    returned_app, timer, _root = result

    assert init_simulation_calls == [(context._sim, True)]
    assert returned_app is app
    assert timer is True


def test_start_viewer_uses_active_scene_group(monkeypatch):
    _context, _app, _init_simulation_calls, result = _start_viewer(monkeypatch)
    _returned_app, _timer, root = result

    assert root == "active-scene"


def test_reset_sim_and_capture_time_without_graphics(sim_ctx):
    assert sim_ctx.render_interval == 0
    assert sim_ctx.app.getVideoServerCapture() is None
    sim_ctx.step()
    assert sim_ctx.sim.getTimeStamp() > 0.0

    sim_ctx.reset_sim_and_capture_time()

    assert sim_ctx.sim.getTimeStamp() == pytest.approx(0.0)
    sim_ctx.step()
    assert sim_ctx.sim.getTimeStamp() == pytest.approx(sim_ctx.dt)


@pytest.mark.parametrize("render_interval", [0, 3])
def test_wrapped_simulation_context_preserves_render_interval(sim_ctx, render_interval):
    context = SimulationContext.create_from_agx_env(
        sim_ctx.sim, sim_ctx.app, sim_ctx.root, render_interval=render_interval
    )
    assert context.render_interval == render_interval


@pytest.fixture
def restore_thread_count():
    original = agx.getNumThreads()
    try:
        yield
    finally:
        agx.setNumThreads(original)


def test_simulation_sets_explicit_thread_count(restore_thread_count):
    agx.setNumThreads(1)
    context = SimulationContext(SimulationCfg(headless=True, render_interval=0, num_threads=2), agx_args=None)
    try:
        assert agx.getNumThreads() == 2
    finally:
        context.close()


def test_simulation_defaults_to_one_thread(restore_thread_count):
    agx.setNumThreads(2)
    context = SimulationContext(SimulationCfg(headless=True, render_interval=0), agx_args=None)
    try:
        assert agx.getNumThreads() == 1
    finally:
        context.close()


def test_hydra_override_sets_simulation_thread_count(monkeypatch, tmp_path, restore_thread_count):
    task_name = "SimulationNumThreadsTest-v0"
    monkeypatch.setitem(
        gym.registry,
        task_name,
        EnvSpec(
            id=task_name,
            entry_point="agxcave.agxenvs:ManagerBasedEnv",
            kwargs={"env_cfg_entry_point": "agxcave.agxenvs:ManagerBasedEnvCfg"},
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "test",
            "env.sim.num_threads=2",
            "env.sim.headless=true",
            "env.sim.render_interval=0",
            f"hydra.run.dir={tmp_path}",
            "hydra.output_subdir=null",
            "hydra.job.chdir=false",
        ],
    )
    # Restore this task entry while preserving Hydra's lazily registered plugins.
    monkeypatch.delitem(ConfigStore.instance().repo, f"{task_name}.yaml", raising=False)
    resolved_thread_counts = []

    @hydra_task_config(task_name, "")
    def run(env_cfg: ManagerBasedEnvCfg, agent_cfg):
        context = SimulationContext(env_cfg.sim, agx_args=None)
        try:
            resolved_thread_counts.append(env_cfg.sim.num_threads)
            assert agx.getNumThreads() == 2
        finally:
            context.close()

    agx.setNumThreads(1)
    try:
        run()
    finally:
        ConfigStore.instance().repo.pop(f"{task_name}.yaml", None)

    assert resolved_thread_counts == [2]


@pytest.mark.parametrize("value", [0, -1])
def test_simulation_cfg_rejects_invalid_thread_count(value):
    with pytest.raises(ValueError, match="num_threads"):
        SimulationCfg(num_threads=value).validate()


@pytest.mark.parametrize("value", [1, 2, 8])
def test_simulation_cfg_accepts_positive_thread_count(value):
    SimulationCfg(num_threads=value).validate()


@pytest.mark.parametrize("value", [-1, -10])
def test_simulation_cfg_rejects_negative_render_interval(value):
    with pytest.raises(ValueError, match="render_interval"):
        SimulationCfg(render_interval=value).validate()


@pytest.mark.parametrize("value", [0, 1])
def test_simulation_cfg_accepts_render_interval(value):
    SimulationCfg(render_interval=value).validate()


@pytest.mark.parametrize("value", [0.0, -1.0, float("inf"), float("-inf"), float("nan")])
def test_simulation_cfg_rejects_invalid_dt(value):
    with pytest.raises(ValueError, match="dt"):
        SimulationCfg(dt=value).validate()


def test_simulation_cfg_accepts_positive_dt():
    SimulationCfg(dt=0.001).validate()


def test_context_validates_mutated_config_before_applying_to_agx(monkeypatch):
    cfg = SimulationCfg()
    cfg.num_threads = 0
    monkeypatch.setattr(agx, "setNumThreads", lambda _: pytest.fail("AGX was configured"))
    with pytest.raises(ValueError, match="num_threads"):
        SimulationContext(cfg, agx_args=None)


def test_render_does_not_advance_physics(monkeypatch):
    from unittest.mock import Mock

    context = SimulationContext.__new__(SimulationContext)
    context._app = Mock()
    context._sim = Mock()
    context._timer = agx.HighAccuracyTimer(True)
    context._render_interval = 1
    context.render()
    context._app.executeOneStepWithGraphics.assert_called_once_with(context._timer)
    context._sim.stepForward.assert_not_called()
    context._render_interval = 0
    context.render()
    assert context._app.executeOneStepWithGraphics.call_count == 1


@pytest.mark.parametrize("auto_stepping", [False, True])
def test_render_preserves_physics_and_autostepping(sim_ctx, auto_stepping):
    context = SimulationContext.create_from_agx_env(sim_ctx.sim, sim_ctx.app)
    app = sim_ctx.app
    app.setAutoStepping(auto_stepping, False)
    before = sim_ctx.sim.getTimeStamp()

    context.render()

    assert sim_ctx.sim.getTimeStamp() == before
    assert app.getAutoStepping() == auto_stepping
    # The external application's normal stepping behavior must still work afterward.
    app.executeOneStepWithGraphics(context._timer)
    expected = before + sim_ctx.dt if auto_stepping else before
    assert sim_ctx.sim.getTimeStamp() == pytest.approx(expected)


@pytest.mark.parametrize("auto_stepping", [False, True])
def test_render_restores_autostepping_after_error(sim_ctx, monkeypatch, auto_stepping):
    context = SimulationContext.create_from_agx_env(sim_ctx.sim, sim_ctx.app)
    app = sim_ctx.app
    app.setAutoStepping(auto_stepping, False)
    before = sim_ctx.sim.getTimeStamp()

    def fail_render(self, timer):
        assert not self.getAutoStepping()
        raise RuntimeError("Rendering failed")

    monkeypatch.setattr(type(app), "executeOneStepWithGraphics", fail_render)
    with pytest.raises(RuntimeError, match="Rendering failed"):
        context.render()

    assert app.getAutoStepping() == auto_stepping
    assert sim_ctx.sim.getTimeStamp() == before

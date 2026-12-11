from __future__ import annotations

import sys
import subprocess
from textwrap import dedent
from types import SimpleNamespace
from typing import cast

import gymnasium as gym
import pytest
from gymnasium.envs.registration import EnvSpec
from hydra.core.config_store import ConfigStore

try:
    import agx
    import agxRender
    import agxSDK
    import agxcave.agxenvs.sim.simulation_context as simulation_context_module
    from agxcave.agxenvs import ManagerBasedEnvCfg
    from agxcave.agxenvs.sim import SimulationCfg, SimulationContext
    from agxcave.agxenvs.utils.cleanup import CleanupStack
    from agxcave.agxenvs.utils.hydra_utils import hydra_task_config
except Exception:
    pytest.skip(
        "AGX Dynamics bindings are required to import SimulationContext.",
        allow_module_level=True,
    )


def _start_renderer(monkeypatch):
    calls = []

    class App:
        def __init__(self):
            self._options = SimpleNamespace()

        def parseArgumentList(self, args):
            calls.append(("parse", args))
            return True

        def options(self):
            return self._options

        def setAutoStepping(self, _enabled):
            calls.append(("auto", _enabled))

        def beginSession(self):
            calls.append(("begin",))
            return True

    app = App()
    monkeypatch.setattr(simulation_context_module.agxRender, "Application", lambda: app)

    context = SimulationContext.__new__(SimulationContext)
    context._sim = cast(agxSDK.Simulation, SimpleNamespace())
    context._render_interval = 1
    context._cfg = SimulationCfg(headless=True)

    result = context._start_renderer([])

    return context, app, calls, result


def test_start_renderer_initializes_session(monkeypatch):
    context, app, calls, result = _start_renderer(monkeypatch)

    assert result is app
    assert calls == [("parse", []), ("auto", False), ("begin",)]
    assert app.options().simulation is context._sim
    assert app.options().headless


def test_reset_sim_and_capture_time_without_graphics(sim_ctx):
    assert sim_ctx.render_interval == 0
    assert sim_ctx.app is None
    sim_ctx.step()
    assert sim_ctx.sim.getTimeStamp() > 0.0

    sim_ctx.reset_sim_and_capture_time()

    assert sim_ctx.sim.getTimeStamp() == pytest.approx(0.0)
    sim_ctx.step()
    assert sim_ctx.sim.getTimeStamp() == pytest.approx(sim_ctx.dt)


@pytest.mark.parametrize("render_interval", [0, 3])
def test_wrapped_simulation_context_preserves_render_interval(sim_ctx, render_interval):
    context = SimulationContext.create_from_agx_env(sim_ctx.sim, sim_ctx.app, render_interval=render_interval)
    assert context.render_interval == render_interval


def test_wrapped_simulation_context_rejects_cleanup_without_releasing_owner(sim_ctx):
    context = SimulationContext.create_from_agx_env(sim_ctx.sim, sim_ctx.app, sim_ctx.root)

    with pytest.raises(RuntimeError, match="does not own the AGX process"):
        context.close()

    assert context.sim is sim_ctx.sim
    assert SimulationContext._singleton is sim_ctx
    sim_ctx.step()


@pytest.mark.parametrize("failure_type", ["RuntimeError", "KeyboardInterrupt"])
def test_context_propagates_native_cleanup_errors(failure_type):
    # Isolate the failure so this test need not retry unconfirmed native cleanup.
    script = dedent("""
        import sys
        import agxSDK
        import pytest
        from agxcave.agxenvs.sim import SimulationCfg, SimulationContext
        from agxcave.agxenvs.sim.simulation_context import ExitException

        cfg = SimulationCfg(headless=True, render_interval=0)
        context = SimulationContext(cfg, agx_args=None)
        simulation = context.sim
        failure_type = {"RuntimeError": RuntimeError, "KeyboardInterrupt": KeyboardInterrupt}[sys.argv[1]]
        failure = failure_type("native cleanup failed")
        calls = []

        def fail_cleanup(sim, flags, remove_all):
            calls.append(sim)
            # Fail before running any real cleanup; recovery is not established.
            raise failure

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(agxSDK.Simulation, "cleanup", fail_cleanup)
            with pytest.raises(failure_type) as result:
                context.close()
            assert result.value is failure
            assert context._sim is simulation
            assert SimulationContext._singleton is context
            assert context.sim is simulation
            with pytest.raises(ExitException, match="already exists"):
                SimulationContext(cfg, agx_args=None)
            assert calls == [simulation]
            assert context._sim is simulation
            assert SimulationContext._singleton is context
    """)
    result = subprocess.run([sys.executable, "-c", script, failure_type], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("owner_kind", ["base", "subclass"])
def test_base_and_subclass_contexts_share_singleton_lifecycle(monkeypatch, owner_kind):
    class DerivedContext(SimulationContext):
        pass

    class ShadowingContext(DerivedContext):
        # A subclass-local attribute must not bypass process-wide ownership.
        _singleton = None

    def reject_native_initialization(num_threads):
        pytest.fail("A second context reached native initialization")

    assert SimulationContext._singleton is None
    # Restore the marker even if a regression leaves a closed subclass registered.
    monkeypatch.setattr(SimulationContext, "_singleton", None)
    cfg = SimulationCfg(headless=True, render_interval=0)
    owner_type = SimulationContext if owner_kind == "base" else DerivedContext
    with CleanupStack() as cleanup:
        context = owner_type(cfg, agx_args=None)
        cleanup.callback(context.close)
        assert SimulationContext._singleton is context
        with monkeypatch.context() as patch:
            # Catch a broken singleton check before it creates overlapping AGX contexts.
            patch.setattr(agx, "setNumThreads", reject_native_initialization)
            for candidate in (SimulationContext, DerivedContext, ShadowingContext):
                with pytest.raises(simulation_context_module.ExitException, match="already exists"):
                    candidate(cfg, agx_args=None)

    assert SimulationContext._singleton is None
    with CleanupStack() as cleanup:
        replacement = SimulationContext(cfg, agx_args=None)
        cleanup.callback(replacement.close)
        replacement.step()


def test_context_releases_simulation_and_singleton_after_successful_cleanup():
    context = SimulationContext(SimulationCfg(headless=True, render_interval=0), agx_args=None)
    try:
        context.close()
        assert SimulationContext._singleton is None
        assert context._sim is None
        assert context.app is None
        assert context.root is None
        with pytest.raises(RuntimeError, match="Simulation Context has been closed"):
            _ = context.sim

        replacement = SimulationContext(SimulationCfg(headless=True, render_interval=0), agx_args=None)
        replacement.close()
    finally:
        if SimulationContext._singleton is not None:
            SimulationContext._singleton.close()


@pytest.fixture
def restore_thread_count():
    original = agx.getNumThreads()
    try:
        yield
    finally:
        agx.setNumThreads(original)


def test_simulation_sets_explicit_thread_count(restore_thread_count):
    agx.setNumThreads(1)
    with CleanupStack() as cleanup:
        context = SimulationContext(SimulationCfg(headless=True, render_interval=0, num_threads=2), agx_args=None)
        cleanup.callback(context.close)
        assert agx.getNumThreads() == 2


def test_simulation_defaults_to_one_thread(restore_thread_count):
    agx.setNumThreads(2)
    with CleanupStack() as cleanup:
        context = SimulationContext(SimulationCfg(headless=True, render_interval=0), agx_args=None)
        cleanup.callback(context.close)
        assert agx.getNumThreads() == 1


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
        with CleanupStack() as cleanup:
            context = SimulationContext(env_cfg.sim, agx_args=None)
            cleanup.callback(context.close)
            resolved_thread_counts.append(env_cfg.sim.num_threads)
            assert agx.getNumThreads() == 2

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


def test_render_reports_ended_application_session(sim_ctx):
    from agxcave.agxenvs.sim.simulation_context import ExitException

    # A real Application without an active session returns false from stepFrame().
    context = SimulationContext.create_from_agx_env(sim_ctx.sim, agxRender.Application())
    before = sim_ctx.sim.getTimeStamp()
    with pytest.raises(ExitException, match="viewer session ended"):
        context.render()
    assert sim_ctx.sim.getTimeStamp() == before


def test_render_does_not_advance_physics():
    from unittest.mock import Mock

    context = SimulationContext.__new__(SimulationContext)
    context._app = Mock()
    context._app.getAutoStepping.return_value = False
    context._app.stepFrame.return_value = True
    context._sim = Mock()
    context._render_interval = 1
    viewer = Mock()

    context.render(viewer=viewer)

    viewer.prepare_render.assert_called_once_with()
    context._app.stepFrame.assert_called_once_with()
    context._sim.stepForward.assert_not_called()

    context.render()
    assert context._app.stepFrame.call_count == 2
    viewer.prepare_render.assert_called_once_with()

    context._render_interval = 0
    context.render(viewer=viewer)
    assert context._app.stepFrame.call_count == 2
    viewer.prepare_render.assert_called_once_with()


@pytest.mark.parametrize("render", [False, True])
def test_step_prepares_viewer_only_when_rendering(sim_ctx, render):
    from unittest.mock import Mock

    app = FrameApplication(sim_ctx.sim)
    context = SimulationContext.create_from_agx_env(sim_ctx.sim, cast(agxRender.Application, app))
    viewer = Mock()
    before = sim_ctx.sim.getTimeStamp()

    context.step(render=render, viewer=viewer)

    assert sim_ctx.sim.getTimeStamp() == pytest.approx(before + sim_ctx.dt)
    assert viewer.prepare_render.call_count == int(render)


class FrameApplication:
    """Model the renderer's frame contract with a real AGX simulation."""

    def __init__(self, sim):
        self.sim = sim
        self.auto_stepping = False

    def getAutoStepping(self):
        return self.auto_stepping

    def setAutoStepping(self, enabled):
        self.auto_stepping = enabled

    def stepFrame(self):
        if self.auto_stepping:
            self.sim.stepForward()
        return True


@pytest.mark.parametrize("auto_stepping", [False, True])
def test_render_preserves_physics_and_autostepping(sim_ctx, auto_stepping):
    app = FrameApplication(sim_ctx.sim)
    context = SimulationContext.create_from_agx_env(sim_ctx.sim, cast(agxRender.Application, app))
    app.setAutoStepping(auto_stepping)
    before = sim_ctx.sim.getTimeStamp()

    context.render()

    assert sim_ctx.sim.getTimeStamp() == before
    assert app.getAutoStepping() == auto_stepping
    # The external application's normal stepping behavior must still work afterward.
    assert app.stepFrame()
    expected = before + sim_ctx.dt if auto_stepping else before
    assert sim_ctx.sim.getTimeStamp() == pytest.approx(expected)


@pytest.mark.parametrize("auto_stepping", [False, True])
def test_render_restores_autostepping_after_error(sim_ctx, monkeypatch, auto_stepping):
    app = FrameApplication(sim_ctx.sim)
    context = SimulationContext.create_from_agx_env(sim_ctx.sim, cast(agxRender.Application, app))
    app.setAutoStepping(auto_stepping)
    before = sim_ctx.sim.getTimeStamp()

    def fail_render():
        assert not app.getAutoStepping()
        raise RuntimeError("Rendering failed")

    monkeypatch.setattr(app, "stepFrame", fail_render)
    with pytest.raises(RuntimeError, match="Rendering failed"):
        context.render()

    assert app.getAutoStepping() == auto_stepping
    assert sim_ctx.sim.getTimeStamp() == before

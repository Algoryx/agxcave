from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from types import SimpleNamespace
from typing import Any, cast

import pytest
import numpy as np
import torch

from agxcave.agxenvs.utils.cleanup import CleanupStack

try:
    from agxcave.agxenvs import ManagerBasedEnv
    import agxcave.agxenvs.manager_based_env as environment_module
    from agxcave.agxenvs.manager_based_env_cfg import ManagerBasedEnvCfg, TerminationsCfg
    from agxcave.agxenvs.managers import (
        CommandManager,
        ObservationGroupCfg,
        ObservationManager,
        ObservationTermCfg,
        TerminationTermCfg,
    )
    from agxcave.agxenvs.managers.manager_base import ManagerTermBase
    from agxcave.agxenvs.scene import InteractiveScene, InteractiveSceneCfg
    from agxcave.agxenvs.scene.scene_decorator import SceneDecorator
    from agxcave.agxenvs.sim import SimulationCfg, SimulationContext
    from agxcave.agxenvs.sim.simulation_context import ExitException
    from agxcave.agxenvs.ui import Viewer
except Exception:
    pytest.skip(
        "AGX Dynamics bindings are required to import ManagerBasedEnv.",
        allow_module_level=True,
    )


_OWNED_ATTRIBUTES = (
    "scene",
    "command_manager",
    "action_manager",
    "reward_manager",
    "curriculum_manager",
    "observation_manager",
    "cost_manager",
    "event_manager",
    "termination_manager",
    "teleoperation_manager",
)


def _empty_env_cfg() -> ManagerBasedEnvCfg:
    return ManagerBasedEnvCfg(
        sim=SimulationCfg(headless=True, render_interval=0),
        decimation=1,
        scene=InteractiveSceneCfg(),
        observations=SimpleNamespace(),
        actions=SimpleNamespace(),
        rewards=SimpleNamespace(),
        terminations=TerminationsCfg(max_steps=TerminationTermCfg(func=lambda env: torch.tensor(False))),
    )


@pytest.mark.parametrize("class_based", [False, True])
def test_manager_terms_see_initialized_buffers_during_construction(class_based: bool):
    """Verifies that buffers are initialized before managers."""
    calls: list[str] = []

    def check_initial_state(env: ManagerBasedEnv) -> None:
        assert env.step_count == 0
        assert env.total_step_count == 0
        assert env._sim_step_count == 0
        assert env.extras == {}

    def observe(env: ManagerBasedEnv) -> torch.Tensor:
        check_initial_state(env)
        calls.append("observe")
        return torch.tensor([[float(env.step_count)]], device=env.device)

    class InitialStateObservation(ManagerTermBase):
        def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedEnv):
            super().__init__(cfg, env)
            check_initial_state(env)
            calls.append("construct")

        def __call__(self, env: ManagerBasedEnv) -> torch.Tensor:
            return observe(env)

    class InitialStateGroup(ObservationGroupCfg):
        # The manager resolves class-based terms to callable instances.
        state = ObservationTermCfg(
            func=cast(Callable[..., torch.Tensor], InitialStateObservation) if class_based else observe
        )

    cfg = _empty_env_cfg()
    cfg.observations = SimpleNamespace(policy=InitialStateGroup())
    with CleanupStack() as cleanup:
        env = ManagerBasedEnv(cfg)
        cleanup.callback(env.close)
        assert calls == (["construct", "observe"] if class_based else ["observe"])
        assert env.observation_manager.space["policy"].shape == (1,)


@pytest.mark.parametrize("decimation", [1, 4])
def test_episode_counter_lifecycle_with_real_steps(decimation: int, monkeypatch: pytest.MonkeyPatch):
    from agxcave.agxenvs.managers import CostTermCfg, CurriculumTermCfg, RewardTermCfg
    from agxcave.agxenvs.relaxation import ResetRelaxationResult

    observations: list[tuple[int, int]] = []
    callbacks: list[tuple[str, int, int]] = []
    evaluations: list[tuple[str, int, int]] = []
    relaxation_counts: list[tuple[int, int, int]] = []

    def observe(env: ManagerBasedEnv) -> torch.Tensor:
        observations.append((env.step_count, env.total_step_count))
        return torch.tensor([[float(env.step_count)]])

    class CounterHistory(ObservationGroupCfg):
        counter = ObservationTermCfg(func=observe, num_steps=3)

    class Curriculum(ManagerTermBase):
        def __call__(self, env: ManagerBasedEnv):
            callbacks.append(("curriculum.compute", env.step_count, env.total_step_count))
            return {}

        def reset(self):
            callbacks.append(("curriculum.reset", self._env.step_count, self._env.total_step_count))

    class Reward(ManagerTermBase):
        def __call__(self, env: ManagerBasedEnv):
            evaluations.append(("reward", env.step_count, env.total_step_count))
            return 0.0

        def reset(self):
            callbacks.append(("reward.reset", self._env.step_count, self._env.total_step_count))

    def terminate(env: ManagerBasedEnv):
        evaluations.append(("termination", env.step_count, env.total_step_count))
        return torch.tensor(env.step_count >= 3)

    def cost(env: ManagerBasedEnv):
        evaluations.append(("cost", env.step_count, env.total_step_count))
        return torch.tensor(1.0)

    cfg = _empty_env_cfg()
    cfg.decimation = decimation
    cfg.observations = SimpleNamespace(policy=CounterHistory())
    cfg.curriculums = {"counter": CurriculumTermCfg(func=Curriculum)}
    cfg.rewards = SimpleNamespace(counter=RewardTermCfg(func=Reward, weight=1.0))
    cfg.costs = SimpleNamespace(counter=CostTermCfg(func=cost, weight=1.0))
    cfg.terminations = TerminationsCfg(max_steps=TerminationTermCfg(func=terminate, time_out=True))
    with CleanupStack() as cleanup:
        env = ManagerBasedEnv(cfg)
        cleanup.callback(env.close)

        # Exercise real physics during the scene-owned relaxation phase without a task asset.
        def relax():
            for _ in range(2):
                env._sim_ctx.step(render=False)
            relaxation_counts.append((env.step_count, env.total_step_count, env._sim_step_count))
            return ResetRelaxationResult(steps=2, stable=True)

        monkeypatch.setattr(env.scene, "post_reset_relaxation", relax)
        observations.clear()  # Exclude construction-time shape inference.
        obs, _ = env.reset()
        assert observations == [(0, 0)]  # Exactly one initial history sample.
        torch.testing.assert_close(obs["policy"], torch.tensor([[0.0, 0.0, 0.0]]))
        assert (env.step_count, env.total_step_count, env._sim_step_count) == (0, 0, 0)
        callbacks.clear()
        evaluations.clear()

        for step in range(1, 4):
            idle_ticks = int(step > 1)
            obs, _, terminated, truncated, info = env.step(torch.empty(0))
            assert not terminated
            assert truncated == (step == 3)
            assert (env.step_count, env.total_step_count, env._sim_step_count) == (
                step,
                step,
                step * decimation + idle_ticks,
            )
            assert observations[-1] == (step, step)
            assert evaluations[-3:] == [("termination", step, step), ("reward", step, step), ("cost", step, step)]
            assert info["extras"]["episode_length"] == step
            assert info["extras"]["total_step_count"] == step
            assert info["extras"]["sim_step_count"] == step * decimation + idle_ticks

            if step == 1:
                observation_count = len(observations)
                evaluation_count = len(evaluations)
                history = deepcopy(obs)
                idle_obs, _, _, _, _ = env.step(None)
                assert idle_obs is obs
                torch.testing.assert_close(idle_obs, history)
                assert len(observations) == observation_count
                assert len(evaluations) == evaluation_count
                assert (env.step_count, env.total_step_count, env._sim_step_count) == (1, 1, decimation + 1)

        assert obs is not None  # Action steps return observations; only pre-reset idle calls may return None.
        torch.testing.assert_close(obs["policy"], torch.tensor([[1.0, 2.0, 3.0]]))

        observations.clear()
        obs, _ = env.reset()
        assert callbacks == [("curriculum.compute", 3, 3), ("reward.reset", 3, 3), ("curriculum.reset", 3, 3)]
        assert observations == [(0, 3)]
        assert relaxation_counts == [(0, 0, 0), (3, 3, 3 * decimation + 1)]
        assert (env.step_count, env.total_step_count, env._sim_step_count) == (0, 3, 3 * decimation + 1)
        torch.testing.assert_close(obs["policy"], torch.tensor([[0.0, 0.0, 0.0]]))
        env.step(torch.empty(0))
        assert observations[-1] == (1, 4)
        assert (env.step_count, env.total_step_count, env._sim_step_count) == (1, 4, 4 * decimation + 1)


def test_manager_based_env_close_continues_close_callchain(monkeypatch):
    calls: list[str] = []

    class Viewer:
        def close(self):
            calls.append("viewer.close")

    class Scene:
        viewer = Viewer()

        def __init__(self, cfg, sim_ctx):
            pass

        def close(self):
            assert all(name in vars(env) for name in _OWNED_ATTRIBUTES)
            self.viewer.close()
            calls.append("scene.close")

    class SimCtx:
        def __init__(self, cfg, agx_args):
            pass

        def close(self):
            assert all(name in vars(env) for name in _OWNED_ATTRIBUTES)
            calls.append("sim_ctx.close")

    monkeypatch.setattr(environment_module, "SimulationContext", SimCtx)
    monkeypatch.setattr(environment_module, "InteractiveScene", Scene)
    monkeypatch.setattr(
        CommandManager, "set_debug_vis", lambda self, enabled: calls.append(f"command.debug_vis:{enabled}")
    )
    env = ManagerBasedEnv(_empty_env_cfg())
    assert env.viewer is env.scene.viewer
    ManagerBasedEnv.close(env)
    env.close()

    assert calls == ["command.debug_vis:False", "viewer.close", "scene.close", "sim_ctx.close"]
    assert not set(_OWNED_ATTRIBUTES).intersection(vars(env))


@pytest.mark.parametrize("stage", ["decorator", "scene", "command", "observation", "spaces"])
def test_failed_environment_construction_releases_context_and_completed_managers(monkeypatch, stage):
    calls: list[str] = []
    scene_close = InteractiveScene.close
    context_close = SimulationContext.close

    def close_scene(scene):
        calls.append("scene.close")
        scene_close(scene)

    def close_context(context):
        calls.append("context.close")
        context_close(context)

    def fail(*args, **kwargs):
        raise RuntimeError("initialization failed")

    env = ManagerBasedEnv.__new__(ManagerBasedEnv)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(InteractiveScene, "close", close_scene)
            patch.setattr(SimulationContext, "close", close_context)
            patch.setattr(CommandManager, "set_debug_vis", lambda self, enabled: calls.append("command.debug_vis"))
            if stage == "decorator":
                patch.setattr(SceneDecorator, "__init__", fail)
            elif stage == "scene":
                patch.setattr(InteractiveScene, "_create_viewer", fail)
            elif stage == "command":
                patch.setattr(CommandManager, "__init__", fail)
            elif stage == "observation":
                patch.setattr(ObservationManager, "__init__", fail)
            else:
                patch.setattr(ManagerBasedEnv, "_configure_gym_spaces", fail)

            with pytest.raises(RuntimeError, match="initialization failed"):
                env.__init__(_empty_env_cfg())

        expected = ["context.close"]
        if stage not in ("decorator", "scene"):
            expected.insert(0, "scene.close")
        if stage in ("observation", "spaces"):
            expected.insert(0, "command.debug_vis")
        assert calls == expected
        assert not set(_OWNED_ATTRIBUTES).intersection(vars(env))
        assert SimulationContext._singleton is None
        # Closing again does nothing.
        env.close()
        # Context is safe to reuse.
        with CleanupStack() as cleanup:
            replacement = ManagerBasedEnv(_empty_env_cfg())
            cleanup.callback(replacement.close)
    finally:
        # Also clean up when a regression leaves a context behind.
        if SimulationContext._singleton is not None:
            SimulationContext._singleton.close()


@pytest.mark.parametrize(
    "failures", [("command",), ("scene",), ("context",), ("command", "scene"), ("command", "scene", "context")]
)
def test_environment_close_attempts_all_stages_and_is_idempotent_after_failure(monkeypatch, failures):
    calls: list[str] = []
    scene_close = InteractiveScene.close
    context_close = SimulationContext.close

    def hide_commands(manager, enabled):
        calls.append("command")
        if "command" in failures:
            raise RuntimeError("command cleanup failed")

    def close_scene(scene):
        calls.append("scene")
        scene_close(scene)
        if "scene" in failures:
            raise RuntimeError("scene cleanup failed")

    def close_context(context):
        calls.append("context")
        context_close(context)
        if "context" in failures:
            raise RuntimeError("context cleanup failed")

    monkeypatch.setattr(CommandManager, "set_debug_vis", hide_commands)
    monkeypatch.setattr(InteractiveScene, "close", close_scene)
    monkeypatch.setattr(SimulationContext, "close", close_context)
    env = ManagerBasedEnv(_empty_env_cfg())
    try:
        with pytest.raises(RuntimeError, match=f"{failures[-1]} cleanup failed") as error:
            env.close()
        current_error: BaseException | None = error.value
        for stage in reversed(failures):
            assert isinstance(current_error, RuntimeError)
            assert str(current_error) == f"{stage} cleanup failed"
            current_error = current_error.__context__
        assert current_error is None
        # Closing again does nothing.
        env.close()
        assert calls == ["command", "scene", "context"]
        assert not set(_OWNED_ATTRIBUTES).intersection(vars(env))
        assert SimulationContext._singleton is None
    finally:
        # Also clean up when a regression leaves a context behind.
        if SimulationContext._singleton is not None:
            context_close(SimulationContext._singleton)


def test_failed_construction_keeps_original_error_when_rollback_raises(monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError("observation initialization failed")

    def hide_commands(manager, enabled):
        raise RuntimeError("command cleanup failed")

    monkeypatch.setattr(ObservationManager, "__init__", fail)
    monkeypatch.setattr(CommandManager, "set_debug_vis", hide_commands)
    env = ManagerBasedEnv.__new__(ManagerBasedEnv)
    try:
        with pytest.raises(RuntimeError, match="command cleanup failed") as error:
            env.__init__(_empty_env_cfg())
        assert isinstance(error.value.__context__, ValueError)
        assert str(error.value.__context__) == "observation initialization failed"
        assert not set(_OWNED_ATTRIBUTES).intersection(vars(env))
        assert SimulationContext._singleton is None
        env.close()
    finally:
        # Also clean up when a regression leaves a context behind.
        if SimulationContext._singleton is not None:
            SimulationContext._singleton.close()


def test_failed_environment_construction_preserves_existing_context(sim_ctx):
    with pytest.raises(ExitException, match="already exists"):
        ManagerBasedEnv(_empty_env_cfg())

    assert SimulationContext._singleton is sim_ctx
    sim_ctx.step()


def test_manager_based_env_exposes_current_simulation_context_objects(sim_ctx, monkeypatch):
    env = ManagerBasedEnv.__new__(ManagerBasedEnv)
    env._sim_ctx = sim_ctx

    assert env.sim is sim_ctx.sim
    assert env.app is sim_ctx.app is None
    assert env.root is sim_ctx.root

    # Context teardown must be reflected immediately rather than leaving stale aliases.
    with monkeypatch.context() as patch:
        patch.setattr(sim_ctx, "_app", None)
        patch.setattr(sim_ctx, "_sim", None)

        assert env.app is None
        assert env.root is None
        with pytest.raises(RuntimeError, match="Simulation Context has been closed"):
            _ = env.sim


@pytest.mark.parametrize("attribute", ["sim", "app", "root"])
def test_manager_based_env_simulation_context_properties_are_read_only(attribute):
    env = ManagerBasedEnv.__new__(ManagerBasedEnv)

    with pytest.raises(AttributeError):
        setattr(env, attribute, object())


def test_empty_optional_managers_support_reset_and_compute(reset_env):
    assert reset_env.cost_manager.active_terms == []
    assert reset_env.event_manager.active_terms == []
    assert reset_env.curriculum_manager.active_terms == []
    assert reset_env.teleoperation_manager.active_terms == []

    assert reset_env.cost_manager.reset() == {}
    assert reset_env.event_manager.reset() == {}
    assert reset_env.curriculum_manager.reset() == {}
    assert reset_env.teleoperation_manager.reset() == {}

    assert reset_env.cost_manager.compute(dt=0.0) == 0.0
    assert reset_env.cost_manager.compute(dt=0.01) == 0.0
    assert reset_env.curriculum_manager.compute() is None
    assert reset_env.event_manager.apply(mode="reset") is None
    assert reset_env.teleoperation_manager.compute() == (None, {})


@pytest.mark.parametrize("cost_configuration", ["absent", "empty", "terms"])
def test_environment_always_constructs_managers_and_preserves_cost_info(cost_configuration):
    from agxcave.agxenvs.manager_based_env_cfg import ManagerBasedEnvCfg, TerminationsCfg
    from agxcave.agxenvs.managers import (
        CostManager,
        CostTermCfg,
        CurriculumManager,
        EventManager,
        TeleoperationManager,
        TerminationTermCfg,
    )
    from agxcave.agxenvs.scene import InteractiveSceneCfg
    from agxcave.agxenvs.sim import SimulationCfg

    costs_configured = cost_configuration != "absent"
    costs = (
        SimpleNamespace(running=CostTermCfg(func=lambda env: torch.tensor(2.0), weight=1.0))
        if cost_configuration == "terms"
        else {}
        if costs_configured
        else None
    )
    cfg = ManagerBasedEnvCfg(
        sim=SimulationCfg(headless=True, render_interval=0),
        decimation=1,
        scene=InteractiveSceneCfg(),
        observations=SimpleNamespace(),
        actions=SimpleNamespace(),
        rewards=SimpleNamespace(),
        terminations=TerminationsCfg(max_steps=TerminationTermCfg(func=lambda env: torch.tensor(False))),
        costs=costs,
    )
    with CleanupStack() as cleanup:
        env = ManagerBasedEnv(cfg)
        cleanup.callback(env.close)
        assert isinstance(env.cost_manager, CostManager)
        assert isinstance(env.curriculum_manager, CurriculumManager)
        assert isinstance(env.event_manager, EventManager)
        assert isinstance(env.teleoperation_manager, TeleoperationManager)
        assert len(env.get_manager_summaries()) == 9

        _, reset_info = env.reset()
        _, reward, terminated, truncated, step_info = env.step(torch.empty(0))

        expected_step_cost = 2.0 * env.step_dt if cost_configuration == "terms" else 0.0
        for info, expected_cost in ((reset_info, 0.0), (step_info, expected_step_cost)):
            assert ("cost" in info) == costs_configured
            if costs_configured:
                assert info["cost"] == pytest.approx(expected_cost)
        assert env.cost_buf == pytest.approx(expected_step_cost)
        assert reward == 0.0
        assert not terminated
        assert not truncated
        assert step_info["action_source"] == "agent"
        assert "teleop_override" not in step_info

        # Empty teleoperation leaves idle steps idle and preserves cached observations.
        _, reward, terminated, truncated, idle_info = env.step(None)
        assert reward == 0.0
        assert not terminated
        assert not truncated
        assert idle_info["action_source"] == "none"
        assert idle_info["extras"] == env.extras


def test_viewer_close_releases_orbit_target_references():
    viewer = Viewer.__new__(Viewer)
    import agx
    from agxcave.agxenvs.ui.viewer import _OrbitSubmission

    viewer._last_orbit_submission = _OrbitSubmission(agx.Vec3(), agx.Vec3(), agx.Vec3(), agx.Vec3())
    viewer._tracked_orbit = None

    Viewer.close(viewer)

    assert viewer._last_orbit_submission is None


def test_step_scores_current_command_and_observes_next_command(reset_env):
    from agxcave.agxenvs.managers import RewardManager, RewardTermCfg

    command = 1.0
    observed_commands: list[float] = []

    def update_command(dt):
        nonlocal command
        command = -1.0

    def observe_command():
        observed_commands.append(command)
        return {"policy": torch.tensor([command])}

    reset_env.cfg.sim.render_interval = 0
    reset_env._sim_ctx.step = lambda *, render, viewer: None
    reset_env.action_manager = SimpleNamespace(process_action=lambda action: None, apply_action=lambda: None)
    reset_env.reward_manager = RewardManager(
        SimpleNamespace(score=RewardTermCfg(func=lambda env: torch.tensor(command), weight=1.0)), reset_env
    )
    reset_env.command_manager = SimpleNamespace(compute=update_command)
    reset_env.observation_manager = SimpleNamespace(compute=observe_command)

    obs, reward, _, _, _ = reset_env.step(torch.zeros(1))

    assert reward == pytest.approx(reset_env.step_dt)
    assert obs["policy"].item() == -1.0
    assert observed_commands == [-1.0]


@pytest.mark.parametrize(
    ("stable", "failure_stage"),
    [
        (True, None),
        (False, None),
        (True, "scene.reset"),
        (True, "event.apply"),
        (True, "scene.post_reset_relaxation"),
        (True, "sensor.reset_after_relaxation"),
    ],
)
def test_manager_based_env_reset_relaxes_after_events_before_initial_compute(stable, failure_stage):
    from agxcave.agxenvs.managers import TeleoperationManager
    from agxcave.agxenvs.relaxation import ResetRelaxationResult

    calls: list[str] = []
    failure = RuntimeError("scene preparation failed")

    def record_preparation(stage):
        calls.append(stage)
        if stage == failure_stage:
            raise failure

    class Sensor:
        def reset_after_relaxation(self, steps: int):
            assert steps == 2
            record_preparation("sensor.reset_after_relaxation")

    class Scene:
        scene_decorator = None
        sensors = {"sensor": Sensor()}

        def update_overlay(self, context):
            pass

        def reset(self):
            record_preparation("scene.reset")

        def post_reset_relaxation(self):
            record_preparation("scene.post_reset_relaxation")
            return ResetRelaxationResult(steps=2, stable=stable)

    class Manager:
        def __init__(self, name: str):
            self.name = name

        def reset(self):
            calls.append(f"{self.name}.reset")
            return {}

        def apply(self, mode):
            assert mode == "reset"
            record_preparation(f"{self.name}.apply")

    class Curriculum(Manager):
        def compute(self):
            calls.append("curriculum.compute")

    class Observation(Manager):
        def reset(self):
            self.observations = {"policy": torch.zeros(1)}
            return super().reset()

    class ScalarCompute(Manager):
        def compute(self, dt: float):
            calls.append(f"{self.name}.compute:{dt}")
            return 0.0

    env: Any = ManagerBasedEnv.__new__(ManagerBasedEnv)
    env.cfg = SimpleNamespace(costs={})
    env._pending_gymnasium_seed = None
    env._sim_ctx = SimpleNamespace(device=torch.device("cpu"), render_interval=0)
    env.scene = Scene()
    env.extras = {}
    env.command_manager = Manager("command")
    env.curriculum_manager = Curriculum("curriculum")
    env.action_manager = Manager("action")
    env.observation_manager = Observation("observation")
    env.reward_manager = ScalarCompute("reward")
    env.cost_manager = ScalarCompute("cost")
    env.event_manager = Manager("event")
    env.termination_manager = Manager("termination")
    env.teleoperation_manager = TeleoperationManager(None, env)

    expected_calls = [
        "curriculum.compute",
        "scene.reset",
        "event.apply",
        "scene.post_reset_relaxation",
        "sensor.reset_after_relaxation",
        "action.reset",
        "reward.reset",
        "cost.reset",
        "curriculum.reset",
        "command.reset",
        "event.reset",
        "termination.reset",
        "observation.reset",
        "reward.compute:0.0",
        "cost.compute:0.0",
    ]
    if failure_stage is not None:
        with pytest.raises(RuntimeError) as exc_info:
            ManagerBasedEnv.reset(env)
        assert exc_info.value is failure
        assert calls == expected_calls[: expected_calls.index(failure_stage) + 1]
        assert env.extras["log"] == {}
        return

    obs, info = ManagerBasedEnv.reset(env)

    assert set(obs) == {"policy"}
    assert torch.equal(cast(torch.Tensor, obs["policy"]), torch.zeros(1))
    assert cast(dict[str, Any], info)["extras"]["log"]["ResetRelaxation/steps"] == 2
    assert cast(dict[str, Any], info)["extras"]["log"]["ResetRelaxation/stable"] == float(stable)
    assert calls == expected_calls


class PositionBaseline(ManagerTermBase):
    """Capture a physical baseline during the real term reset lifecycle."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.baseline = 0.0

    def reset(self):
        env = cast(Any, self._env)
        self.baseline = env.scene.rigid_bodies["box"].body.getPosition().x()

    def __call__(self, env):
        progress = env.scene.rigid_bodies["box"].body.getPosition().x() - self.baseline
        env.raw_progress.append(progress)
        return torch.tensor(progress)


@pytest.mark.parametrize("manager_kind", ["reward", "cost"])
def test_stateful_term_reset_uses_post_relaxation_state(reset_env, application, manager_kind):
    import agx
    from agxcave.agxenvs.assets import BoxRigidBody, BoxRigidBodyCfg
    from agxcave.agxenvs.managers import (
        CostManager,
        CostTermCfg,
        EventManager,
        EventTermCfg,
        RewardManager,
        RewardTermCfg,
    )
    from agxcave.agxenvs.relaxation import ResetRelaxationResult
    from agxcave.agxenvs.scene import InteractiveScene

    with CleanupStack() as cleanup:
        asset = BoxRigidBody(BoxRigidBodyCfg(name="box", size=(0.1, 0.1, 0.1)))
        cleanup.callback(asset.close)
        scene: Any = InteractiveScene.__new__(InteractiveScene)
        scene._assets = {"box": asset}
        scene._rigid_bodies = {"box": asset}
        scene._terrain = None
        scene._sensors = {}
        scene._frames = {}
        scene.scene_decorator = None
        reset_env.scene = scene
        reset_env.raw_progress = []
        event_calls = []

        def randomize(env):
            event_calls.append("event")
            env.scene.rigid_bodies["box"].body.setPosition(agx.Vec3(2.0, 0.0, 0.0))

        def relax():
            assert asset.body.getPosition().x() == 2.0
            asset.body.setPosition(agx.Vec3(3.0, 0.0, 0.0))
            return ResetRelaxationResult(steps=1, stable=True)

        scene.post_reset_relaxation = relax
        reset_env.event_manager = EventManager(
            SimpleNamespace(randomize=EventTermCfg(func=randomize, mode="reset")), reset_env
        )
        if manager_kind == "reward":
            manager = RewardManager(
                SimpleNamespace(progress=RewardTermCfg(func=PositionBaseline, weight=1.0)), reset_env
            )
            reset_env.reward_manager = manager
        else:
            manager = CostManager(
                SimpleNamespace(
                    progress=CostTermCfg(func=cast(Callable[..., torch.Tensor], PositionBaseline), weight=1.0)
                ),
                reset_env,
            )
            reset_env.cost_manager = manager
        reset_env.reset()
        assert asset.body.getPosition().x() == 3.0
        assert cast(PositionBaseline, manager.get_term_cfg("progress").func).baseline == 3.0
        assert reset_env.raw_progress == [0.0]
        assert event_calls == ["event"]


def test_reset_events_run_after_asset_reset_and_before_reward_reset(reset_env, application):
    import agx
    from agxcave.agxenvs.assets import BoxRigidBody, BoxRigidBodyCfg
    from agxcave.agxenvs.managers import EventManager, EventTermCfg, RewardManager, RewardTermCfg
    from agxcave.agxenvs.relaxation import ResetRelaxationResult
    from agxcave.agxenvs.scene import InteractiveScene

    with CleanupStack() as cleanup:
        asset = BoxRigidBody(BoxRigidBodyCfg(name="box", size=(0.1, 0.1, 0.1)))
        cleanup.callback(asset.close)
        scene: Any = InteractiveScene.__new__(InteractiveScene)
        scene._assets = {"box": asset}
        scene._rigid_bodies = {"box": asset}
        scene._terrain = None
        scene._sensors = {}
        scene._frames = {}
        scene.scene_decorator = None
        scene.post_reset_relaxation = lambda: ResetRelaxationResult(steps=0, stable=True)
        reset_env.scene = scene
        reset_env.raw_progress = []
        event_calls = []

        def randomize(env):
            assert asset.body.getPosition().x() == 0.0
            event_calls.append("event")
            asset.body.setPosition(agx.Vec3(2.0, 0.0, 0.0))

        reset_env.event_manager = EventManager(
            SimpleNamespace(randomize=EventTermCfg(func=randomize, mode="reset")), reset_env
        )
        reset_env.reward_manager = RewardManager(
            SimpleNamespace(progress=RewardTermCfg(func=PositionBaseline, weight=1.0)), reset_env
        )
        asset.body.setPosition(agx.Vec3(9.0, 0.0, 0.0))
        reset_env.reset()
        assert asset.body.getPosition().x() == 2.0
        assert cast(PositionBaseline, reset_env.reward_manager.get_term_cfg("progress").func).baseline == 2.0
        assert reset_env.raw_progress == [0.0]
        assert event_calls == ["event"]


def test_event_cleanup_follows_dependent_managers_without_reapplying_events(reset_env):
    from agxcave.agxenvs.managers import EventManager, EventTermCfg, RewardManager, RewardTermCfg
    from agxcave.agxenvs.managers.manager_base import ManagerTermBase

    calls = []
    reset_env.shared_state = "old"

    class Event(ManagerTermBase):
        def reset(self):
            calls.append("cleanup")
            cast(Any, self._env).shared_state = None

        def __call__(self, env):
            calls.append("apply")
            env.shared_state = "new"

    class Reward(ManagerTermBase):
        def reset(self):
            calls.append("reward")
            env = cast(Any, self._env)
            env.baseline = env.shared_state

        def __call__(self, env):
            return 0.0

    reset_env.event_manager = EventManager(
        SimpleNamespace(event=EventTermCfg(func=cast(Callable[..., None], Event), mode="reset")), reset_env
    )
    reset_env.reward_manager = RewardManager(SimpleNamespace(reward=RewardTermCfg(func=Reward, weight=1.0)), reset_env)
    reset_env.reset()
    assert calls == ["apply", "reward", "cleanup"]
    assert reset_env.baseline == "new"
    assert reset_env.shared_state is None


def test_curriculum_computes_before_scene_reset_and_episode_cleanup(reset_env):
    from agxcave.agxenvs.managers import (
        CurriculumManager,
        CurriculumTermCfg,
        EventManager,
        EventTermCfg,
        RewardManager,
        RewardTermCfg,
    )
    from agxcave.agxenvs.managers.manager_base import ManagerTermBase

    calls = []

    def reward(env):
        return torch.tensor(0.0)

    class Curriculum(ManagerTermBase):
        def __call__(self, env):
            calls.append(
                (
                    "curriculum",
                    env.step_count,
                    env.reward_manager._episode_sums["reward"],
                )
            )
            env.difficulty = 0.4
            return {"difficulty": env.difficulty}

    def scene_reset():
        calls.append(("scene", reset_env.step_count, reset_env.difficulty))

    def event(env):
        calls.append(("event", env.step_count, env.difficulty))

    reset_env.reward_manager = RewardManager(SimpleNamespace(reward=RewardTermCfg(func=reward, weight=1.0)), reset_env)
    reset_env.reward_manager._episode_sums["reward"] = 12.0
    reset_env.curriculum_manager = CurriculumManager({"curriculum": CurriculumTermCfg(func=Curriculum)}, reset_env)
    reset_env.event_manager = EventManager(SimpleNamespace(event=EventTermCfg(func=event, mode="reset")), reset_env)
    reset_env.scene.reset = scene_reset
    reset_env.difficulty = -1.0
    reset_env.reset()
    assert calls == [("curriculum", 37, 12.0), ("scene", 37, 0.4), ("event", 37, 0.4)]
    assert reset_env.extras["log"]["Episode_Reward/reward"] == 12.0


@pytest.mark.parametrize("task_outcome", [None, "fail"])
def test_teleoperation_termination_reports_current_episode(reset_env, task_outcome):
    from agxcave.agxenvs.managers import CurriculumManager, CurriculumTermCfg, TerminationManager, TerminationTermCfg
    from agxcave.agxenvs.mdp.curriculums import DifficultyCurriculum

    outcome = "success"
    manual_stop = False

    def end_with_outcome(env: ManagerBasedEnv, reason: str) -> torch.Tensor:
        done = outcome == reason
        if done:
            env.extras["termination_reason"] = reason
        return torch.tensor(done)

    reset_env.cfg.sim.render_interval = 0
    reset_env._sim_ctx.step = lambda *, render, viewer: None
    reset_env.action_manager.process_action = lambda action: None
    reset_env.action_manager.apply_action = lambda: None
    reset_env.reward = 0.0
    reset_env.teleoperation_manager = SimpleNamespace(
        reset=lambda: {},
        compute=lambda: (torch.zeros(1), {"teleop_terminate_episode": manual_stop}),
    )
    reset_env.termination_manager = TerminationManager(
        SimpleNamespace(
            success=TerminationTermCfg(func=end_with_outcome, params={"reason": "success"}),
            fail=TerminationTermCfg(func=end_with_outcome, params={"reason": "fail"}),
        ),
        reset_env,
    )
    reset_env.curriculum_manager = CurriculumManager(
        {"difficulty": CurriculumTermCfg(func=DifficultyCurriculum)}, reset_env
    )
    curriculum = cast(DifficultyCurriculum, reset_env.curriculum_manager.get_term("difficulty"))

    reset_env.reset()
    _, _, terminated, truncated, info = reset_env.step(None)
    assert terminated and not truncated
    assert info["extras"]["Episode_Termination/success"] == 1
    assert info["extras"]["termination_reason"] == "success"

    outcome = task_outcome
    manual_stop = True
    reset_env.reset()
    assert list(curriculum.success_list) == [1]

    _, _, terminated, truncated, info = reset_env.step(None)
    assert terminated and not truncated
    assert info["teleop_terminate_episode"] is True
    assert info["extras"]["Episode_Termination/success"] == 0
    assert info["extras"]["Episode_Termination/fail"] == int(task_outcome == "fail")
    assert info["extras"].get("termination_reason") == task_outcome

    reset_env.reset()
    assert list(curriculum.success_list) == ([1, 0] if task_outcome == "fail" else [1])


def test_paused_teleoperation_stop_reports_current_episode_after_timeout(reset_env, monkeypatch):
    from agxcave.agxenvs.managers import TerminationManager, TerminationTermCfg
    from agxcave.agxtasks.excavator.mdp.terminations import time_out

    monkeypatch.setattr("agxcave.agxenvs.manager_based_env.time.sleep", lambda _: None)
    reset_env.cfg.sim.render_interval = 0
    reset_env._sim_ctx.step = lambda *, render, viewer: None
    reset_env._sim_ctx.render = lambda *, viewer: None
    reset_env.action_manager.process_action = lambda action: None
    reset_env.action_manager.apply_action = lambda: None
    reset_env.reward = 0.0
    teleop_info = {"teleop_paused": False, "teleop_terminate_episode": False}
    reset_env.teleoperation_manager = SimpleNamespace(
        reset=lambda: {},
        compute=lambda: (torch.zeros(1), teleop_info),
    )
    reset_env.termination_manager = TerminationManager(
        SimpleNamespace(max_steps=TerminationTermCfg(func=time_out, params={"limit": 2}, time_out=True)), reset_env
    )

    reset_env.reset()
    reset_env.step(None)
    _, _, terminated, truncated, info = reset_env.step(None)
    assert not terminated and truncated
    assert info["extras"]["termination_reason"] == "fail"
    assert info["extras"]["Episode_Termination/max_steps"] == 1

    reset_env.reset()
    _, _, terminated, truncated, _ = reset_env.step(None)
    assert not terminated and not truncated
    teleop_info.update(teleop_paused=True, teleop_terminate_episode=True)

    _, _, terminated, truncated, info = reset_env.step(None)
    assert terminated and not truncated
    assert reset_env.step_count == 1
    assert info["extras"].get("termination_reason") is None
    for metadata in (info["extras"], info["extras"]["log"]):
        assert metadata["Episode_Termination/teleoperation"] == 1
        assert metadata["Episode_Termination/max_steps"] == 0


@pytest.mark.parametrize("with_events", [False, True])
def test_reset_initial_consumers_see_zero_episode_counters(reset_env, with_events):
    from agxcave.agxenvs.managers import EventManager, EventTermCfg
    from agxcave.agxenvs.managers.manager_base import ManagerTermBase

    seen = []

    def record(stage):
        seen.append((stage, reset_env.step_count))

    class Manager:
        def __init__(self, name):
            self.name = name

        def reset(self):
            record(self.name + ".reset")
            return {}

        def compute(self, dt=0.0):
            record(self.name + ".compute")
            return 0.0

    class Observation:
        def reset(self):
            record("observation.reset")
            record("observation.compute")
            self.observations = {"policy": torch.zeros(1)}
            return {}

    class Event(ManagerTermBase):
        def __call__(self, env):
            record("event.apply")

        def reset(self):
            record("event.reset")

    reset_env.command_manager = Manager("command")
    reset_env.action_manager = Manager("action")
    reset_env.observation_manager = Observation()
    reset_env.reward_manager = Manager("reward")
    reset_env.cost_manager = Manager("cost")
    reset_env.termination_manager = Manager("termination")
    reset_env.teleoperation_manager = Manager("teleoperation")
    if with_events:
        reset_env.event_manager = EventManager(
            SimpleNamespace(event=EventTermCfg(func=cast(Callable[..., None], Event), mode="reset")), reset_env
        )
    reset_env.reset()
    assert seen
    reset_callbacks = [
        (stage, step) for stage, step in seen if not stage.endswith(".compute") and stage != "observation.reset"
    ]
    initial_computations = [(stage, step) for stage, step in seen if stage.endswith(".compute")]
    assert reset_callbacks
    assert all(step == 37 for _, step in reset_callbacks), seen
    # Observation reset now also computes the initial history sample.
    assert ("observation.reset", 0) in seen
    assert [stage for stage, _ in initial_computations] == ["observation.compute", "reward.compute", "cost.compute"]
    assert all(step == 0 for _, step in initial_computations), seen
    assert reset_env.step_count == 0
    assert reset_env.total_step_count == 137
    assert reset_env._sim_step_count == 274


def test_lift_timeout_truncates_on_configured_action_step():
    from agxcave.agxtasks.manipulation.lift.lift_env_cfg import LiftTerminationsCfg

    cfg = _empty_env_cfg()
    max_steps = LiftTerminationsCfg().max_steps
    max_steps.params["limit"] = 2
    cfg.terminations = TerminationsCfg(max_steps=max_steps)
    with CleanupStack() as cleanup:
        env = ManagerBasedEnv(cfg)
        cleanup.callback(env.close)
        env.reset()

        _, _, terminated, truncated, _ = env.step(torch.empty(0))
        assert not terminated and not truncated

        _, _, terminated, truncated, _ = env.step(torch.empty(0))
        assert not terminated and truncated


@pytest.mark.parametrize("teleop_termination", [False, True])
def test_step_uses_public_metric_snapshots(monkeypatch: pytest.MonkeyPatch, teleop_termination: bool):
    from agxcave.agxenvs.managers import CurriculumTermCfg, RewardTermCfg

    cfg = _empty_env_cfg()
    cfg.rewards = SimpleNamespace(score=RewardTermCfg(func=lambda env: torch.tensor(3.0), weight=2.0))
    cfg.curriculums = {"progress": CurriculumTermCfg(func=lambda env: {"level": 0.5})}
    cfg.terminations = TerminationsCfg(
        max_steps=TerminationTermCfg(func=lambda env: env.step_count >= 2, time_out=True)
    )
    with CleanupStack() as cleanup:
        env = ManagerBasedEnv(cfg)
        cleanup.callback(env.close)
        env.reset()
        termination_reads: list[dict[str, float]] = []
        get_termination_metrics = env.termination_manager.get_step_metrics

        def termination_metrics() -> dict[str, float]:
            metrics = get_termination_metrics()
            termination_reads.append(metrics)
            return metrics

        monkeypatch.setattr(env.termination_manager, "get_step_metrics", termination_metrics)
        monkeypatch.setattr(
            env.teleoperation_manager,
            "compute",
            lambda: (None, {"teleop_terminate_episode": teleop_termination}),
        )
        _, reward, terminated, truncated, info = env.step(torch.empty(0))
        assert terminated == teleop_termination
        assert not truncated
        assert termination_reads == ([{"Episode_Termination/max_steps": 0}] if teleop_termination else [])
        assert info["extras"]["Episode_Termination/teleoperation"] == int(teleop_termination)
        assert reward == pytest.approx(6.0 * env.step_dt)
        assert info["extras"]["Step_Reward/score"] == 6.0
        assert info["extras"]["Curriculum/progress/level"] == 0.5

        termination_reads.clear()
        _, _, _, truncated, info = env.step(torch.empty(0))
        assert truncated
        assert termination_reads == [{"Episode_Termination/max_steps": 1}]
        assert info["extras"]["Episode_Termination/max_steps"] == 1
        assert info["extras"]["log"]["Episode_Termination/max_steps"] == 1
        _, info = env.reset()
        assert info["extras"]["log"]["Episode_Reward/score"] == pytest.approx(12.0 * env.step_dt)


@pytest.mark.parametrize("teleop_termination", [False, True])
@pytest.mark.parametrize("action_steps", [0, 2])
@pytest.mark.parametrize("with_costs", [False, True])
def test_idle_step_honors_teleoperation_termination(
    monkeypatch: pytest.MonkeyPatch, teleop_termination: bool, action_steps: int, with_costs: bool
):
    from agxcave.agxenvs.managers import CostTermCfg, CurriculumTermCfg

    completed_episodes: list[dict] = []

    def curriculum(env: ManagerBasedEnv):
        completed_episodes.append(deepcopy(env.extras))
        return {}

    cfg = _empty_env_cfg()
    cfg.decimation = 4
    cfg.curriculums = {"progress": CurriculumTermCfg(func=curriculum)}
    if with_costs:
        cfg.costs = SimpleNamespace(score=CostTermCfg(func=lambda env: torch.tensor(1.0), weight=1.0))
    with CleanupStack() as cleanup:
        env = ManagerBasedEnv(cfg)
        cleanup.callback(env.close)
        initial_obs, _ = env.reset()
        for _ in range(action_steps):
            initial_obs = env.step(torch.empty(0))[0]
        # Retained logs must not override the current idle flags or counters.
        env.extras["log"].update(terminated=False, truncated=True, episode_length=99)
        env.extras["retained"] = {"value": "completed episode"}
        before_info = deepcopy(env.extras)
        monkeypatch.setattr(
            env.teleoperation_manager,
            "compute",
            lambda: (None, {"teleop_terminate_episode": teleop_termination}),
        )

        calls: list[str] = []
        step_simulation = env._sim_ctx.step
        get_termination_metrics = env.termination_manager.get_step_metrics

        def step_physics(*, render: bool, viewer):
            calls.append("physics")
            step_simulation(render=render, viewer=viewer)

        def termination_metrics():
            calls.append("termination_metrics")
            return get_termination_metrics()

        def unexpected(*args, **kwargs):
            pytest.fail("Unexpected manager call during an idle step")

        with monkeypatch.context() as idle_patch:
            idle_patch.setattr(env._sim_ctx, "step", step_physics)
            for manager in (
                env.observation_manager,
                env.reward_manager,
                env.cost_manager,
                env.command_manager,
                env.curriculum_manager,
            ):
                idle_patch.setattr(manager, "compute", unexpected)
                idle_patch.setattr(manager, "get_step_metrics", unexpected)
            idle_patch.setattr(env.termination_manager, "compute", unexpected)
            idle_patch.setattr(env.termination_manager, "get_step_metrics", termination_metrics)
            idle_patch.setattr(env.action_manager, "process_action", unexpected)
            idle_patch.setattr(env.action_manager, "apply_action", unexpected)
            idle_patch.setattr(env.event_manager, "apply", unexpected)
            obs, reward, terminated, truncated, info = env.step(None)

        assert obs is initial_obs
        assert reward == 0.0
        assert terminated is teleop_termination
        assert truncated is False
        assert info["teleop_terminate_episode"] is teleop_termination
        assert info["action_source"] == "none"
        assert "cost" not in info  # Idle calls retain the optional cost-info behavior.
        assert calls == (["physics", "termination_metrics"] if teleop_termination else ["physics"])
        extras = info["extras"]
        assert extras == env.extras
        assert extras["terminated"] is terminated
        assert extras["truncated"] is truncated
        assert extras["episode_length"] == action_steps
        assert extras["total_step_count"] == action_steps
        assert extras["sim_step_count"] == action_steps * cfg.decimation + 1
        assert extras["Episode_Termination/teleoperation"] == int(teleop_termination)
        expected_log = before_info["log"]
        if teleop_termination:
            expected_log.update({"Episode_Termination/teleoperation": 1, "Episode_Termination/max_steps": 0})
            assert extras["Episode_Termination/max_steps"] == 0
        assert extras["log"] == expected_log
        assert extras["retained"] == before_info["retained"]
        assert (env.step_count, env.total_step_count, env._sim_step_count) == (
            action_steps,
            action_steps,
            action_steps * cfg.decimation + 1,
        )
        snapshot = deepcopy(info)
        env.reset()
        assert completed_episodes[-1] == {**extras, "log": {}}
        env.step(torch.empty(0))
        assert info == snapshot


@pytest.mark.parametrize("with_log", [False, True])
def test_step_reporting_merge_precedence(monkeypatch: pytest.MonkeyPatch, with_log: bool):
    with CleanupStack() as cleanup:
        env = ManagerBasedEnv(_empty_env_cfg())
        cleanup.callback(env.close)
        env.reset()
        env.extras = {"retained": "completed episode"}
        if with_log:
            env.extras["log"] = {"shared": "log", "episode_length": 99}
        monkeypatch.setattr(env.reward_manager, "get_step_metrics", lambda: {"shared": "reward", "episode_length": -1})
        monkeypatch.setattr(env.curriculum_manager, "get_step_metrics", lambda: {"shared": "curriculum"})

        _, _, terminated, truncated, info = env.step(torch.empty(0))

        extras = info["extras"]
        assert extras["retained"] == "completed episode"
        assert extras["shared"] == ("log" if with_log else "curriculum")
        assert extras["episode_length"] == (99 if with_log else 1)
        assert ("log" in extras) == with_log
        assert extras["sim_step_count"] == env.cfg.decimation
        assert extras["total_step_count"] == 1
        assert extras["terminated"] is terminated is False
        assert extras["truncated"] is truncated is False


def test_info_snapshots_survive_steps_and_automatic_reset():
    from agxcave.agxenvs.managers import CurriculumTermCfg, RewardTermCfg

    completed_episodes: list[dict] = []

    def curriculum(env: ManagerBasedEnv):
        # Reset clears the nested log before curriculum, but retains episode metadata.
        completed_episodes.append(deepcopy(env.extras))
        return {}

    cfg = _empty_env_cfg()
    cfg.curriculums = {"progress": CurriculumTermCfg(func=curriculum)}
    cfg.rewards = SimpleNamespace(score=RewardTermCfg(func=lambda env: torch.tensor(3.0), weight=2.0))
    cfg.terminations = TerminationsCfg(
        max_steps=TerminationTermCfg(func=lambda env: env.step_count >= 2, time_out=True)
    )
    with CleanupStack() as cleanup:
        env = ManagerBasedEnv(cfg)
        cleanup.callback(env.close)
        _, initial_info = env.reset()
        assert completed_episodes == [{"log": {}}]  # No completed episode on initial reset.
        initial_snapshot = deepcopy(initial_info)
        _, _, _, _, step_info = env.step(torch.empty(0))
        step_snapshot = deepcopy(step_info)
        _, _, terminated, truncated, terminal_info = env.step(torch.empty(0))
        assert not terminated and truncated
        terminal_snapshot = deepcopy(terminal_info)

        # Match a vector wrapper: retain terminal info and immediately reset.
        _, reset_info = env.reset()
        reset_snapshot = deepcopy(reset_info)
        assert completed_episodes[-1] == {**terminal_snapshot["extras"], "log": {}}
        assert reset_info["extras"]["log"]["Episode_Reward/score"] == pytest.approx(12.0 * env.step_dt)
        assert reset_info["extras"]["log"]["Episode_Termination/max_steps"] == 1

        _, _, _, _, next_info = env.step(torch.empty(0))
        # Completed-episode reset metrics keep their existing carry-forward behavior.
        assert next_info["extras"]["Episode_Reward/score"] == pytest.approx(12.0 * env.step_dt)
        env.reset()
        assert initial_info == initial_snapshot
        assert step_info == step_snapshot
        assert terminal_info == terminal_snapshot
        assert reset_info == reset_snapshot


@pytest.mark.parametrize("path", ["reset", "action", "idle"])
def test_returned_metadata_mutation_is_isolated(path: str, monkeypatch: pytest.MonkeyPatch):
    keybindings = ["Space: pause"]
    action = np.array([0.25, -0.5], dtype=np.float32)
    teleop_info = {"keybind_info": keybindings, "teleop_action": action}
    with CleanupStack() as cleanup:
        env = ManagerBasedEnv(_empty_env_cfg())
        cleanup.callback(env.close)
        monkeypatch.setattr(env.teleoperation_manager, "reset", lambda: teleop_info)
        monkeypatch.setattr(env.teleoperation_manager, "compute", lambda: (None, teleop_info))
        env.reset()

        def get_info():
            if path == "reset":
                return env.reset()[1]
            return env.step(None if path == "idle" else torch.empty(0))[4]

        info = get_info()
        metadata = info["extras"]["log"] if path == "reset" else info
        # Device-side mutations must not alter already returned metadata.
        keybindings.append("R: reset")
        action[0] = 0.75
        assert metadata["keybind_info"] == ["Space: pause"]
        np.testing.assert_array_equal(metadata["teleop_action"], [0.25, -0.5])

        metadata["keybind_info"].append("caller binding")
        metadata["teleop_action"][1] = 99.0
        assert info["extras"] is not env.extras
        assert info["extras"]["log"] is not env.extras["log"]
        info["extras"]["caller"] = True
        info["extras"]["log"]["ResetRelaxation/steps"] = -1
        assert "caller" not in env.extras
        assert env.extras["log"]["ResetRelaxation/steps"] == 0
        info["caller"] = True
        later_info = get_info()
        later_metadata = later_info["extras"]["log"] if path == "reset" else later_info
        assert "caller" not in later_info
        assert "caller" not in later_info.get("extras", {})
        assert later_metadata["keybind_info"] == ["Space: pause", "R: reset"]
        np.testing.assert_array_equal(later_metadata["teleop_action"], [0.75, -0.5])

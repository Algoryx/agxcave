from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

try:
    from agxCollide import Geometry
    from agxOSG import GeometryNode
    from agxcave.agxenvs import ManagerBasedEnv
    from agxcave.agxenvs.managers.manager_base import ManagerTermBase
    from agxcave.agxenvs.ui import Viewer
except Exception:
    pytest.skip(
        "AGX Dynamics bindings are required to import ManagerBasedEnv.",
        allow_module_level=True,
    )


def test_manager_based_env_close_continues_close_callchain():
    calls: list[str] = []

    class Viewer:
        def close(self):
            calls.append("viewer.close")

    class Scene:
        viewer = Viewer()

        def close(self):
            self.viewer.close()
            calls.append("scene.close")

    class SimCtx:
        def close(self):
            calls.append("sim_ctx.close")

    env: Any = ManagerBasedEnv.__new__(ManagerBasedEnv)
    env._closed = False
    env.scene = Scene()
    assert env.viewer is env.scene.viewer
    env._sim_ctx = SimCtx()
    for attr in (
        "action_manager",
        "observation_manager",
        "reward_manager",
        "cost_manager",
        "command_manager",
        "curriculum_manager",
        "event_manager",
        "termination_manager",
        "teleoperation_manager",
    ):
        setattr(env, attr, object())

    env.command_manager = SimpleNamespace(set_debug_vis=lambda enabled: calls.append(f"command.debug_vis:{enabled}"))
    ManagerBasedEnv.close(env)

    assert calls == ["command.debug_vis:False", "viewer.close", "scene.close", "sim_ctx.close"]


def test_manager_based_env_exposes_current_simulation_context_objects(sim_ctx, monkeypatch):
    env = ManagerBasedEnv.__new__(ManagerBasedEnv)
    env._sim_ctx = sim_ctx

    assert env.sim is sim_ctx.sim
    assert env.app is sim_ctx.app
    assert env.root is sim_ctx.root

    # Context teardown must be reflected immediately rather than leaving stale aliases.
    with monkeypatch.context() as patch:
        patch.setattr(sim_ctx, "_app", None)
        patch.setattr(sim_ctx, "_root", None)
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
    env = ManagerBasedEnv(cfg)
    try:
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
        assert idle_info == {"action_source": "none"}
    finally:
        env.close()


def test_viewer_close_releases_orbit_target_references():
    viewer = Viewer.__new__(Viewer)
    viewer._orbit_marker = cast(Geometry, object())
    viewer._orbit_marker_node = GeometryNode()

    Viewer.close(viewer)

    assert viewer._orbit_marker is None
    assert viewer._orbit_marker_node is None


def test_manager_based_env_reset_relaxes_after_events_before_initial_compute():
    from agxcave.agxenvs.managers import TeleoperationManager

    calls: list[str] = []

    class Scene:
        scene_decorator = None
        sensors = {}

        def update_overlay(self, context):
            pass

        def reset(self):
            calls.append("scene.reset")

        def post_reset_relaxation(self):
            calls.append("scene.post_reset_relaxation")
            return SimpleNamespace(steps=2, stable=True)

    class Manager:
        def __init__(self, name: str):
            self.name = name

        def reset(self):
            calls.append(f"{self.name}.reset")
            return {}

        def apply(self, mode):
            assert mode == "reset"
            calls.append(f"{self.name}.apply")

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
    env._sim_ctx = SimpleNamespace(device=torch.device("cpu"))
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

    obs, info = ManagerBasedEnv.reset(env)

    assert set(obs) == {"policy"}
    assert torch.equal(cast(torch.Tensor, obs["policy"]), torch.zeros(1))
    assert cast(dict[str, Any], info)["extras"]["log"]["ResetRelaxation/steps"] == 2
    assert calls == [
        "curriculum.compute",
        "scene.reset",
        "event.apply",
        "scene.post_reset_relaxation",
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

    asset = BoxRigidBody(BoxRigidBodyCfg(name="box", size=(0.1, 0.1, 0.1)))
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
        manager = RewardManager(SimpleNamespace(progress=RewardTermCfg(func=PositionBaseline, weight=1.0)), reset_env)
        reset_env.reward_manager = manager
    else:
        manager = CostManager(
            SimpleNamespace(progress=CostTermCfg(func=cast(Callable[..., torch.Tensor], PositionBaseline), weight=1.0)),
            reset_env,
        )
        reset_env.cost_manager = manager
    try:
        reset_env.reset()
        assert asset.body.getPosition().x() == 3.0
        assert cast(PositionBaseline, manager.get_term_cfg("progress").func).baseline == 3.0
        assert reset_env.raw_progress == [0.0]
        assert event_calls == ["event"]
    finally:
        asset.close()


def test_reset_events_run_after_asset_reset_and_before_reward_reset(reset_env, application):
    import agx
    from agxcave.agxenvs.assets import BoxRigidBody, BoxRigidBodyCfg
    from agxcave.agxenvs.managers import EventManager, EventTermCfg, RewardManager, RewardTermCfg
    from agxcave.agxenvs.relaxation import ResetRelaxationResult
    from agxcave.agxenvs.scene import InteractiveScene

    asset = BoxRigidBody(BoxRigidBodyCfg(name="box", size=(0.1, 0.1, 0.1)))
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
    try:
        asset.body.setPosition(agx.Vec3(9.0, 0.0, 0.0))
        reset_env.reset()
        assert asset.body.getPosition().x() == 2.0
        assert cast(PositionBaseline, reset_env.reward_manager.get_term_cfg("progress").func).baseline == 2.0
        assert reset_env.raw_progress == [0.0]
        assert event_calls == ["event"]
    finally:
        asset.close()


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
                    env.episode_length_buf.item(),
                    env.reward_manager._episode_sums["reward"],
                )
            )
            env.difficulty = 0.4
            return {"difficulty": env.difficulty}

    def scene_reset():
        calls.append(("scene", reset_env.step_count, reset_env.episode_length_buf.item(), reset_env.difficulty))

    def event(env):
        calls.append(("event", env.step_count, env.episode_length_buf.item(), env.difficulty))

    reset_env.reward_manager = RewardManager(SimpleNamespace(reward=RewardTermCfg(func=reward, weight=1.0)), reset_env)
    reset_env.reward_manager._episode_sums["reward"] = 12.0
    reset_env.curriculum_manager = CurriculumManager({"curriculum": CurriculumTermCfg(func=Curriculum)}, reset_env)
    reset_env.event_manager = EventManager(SimpleNamespace(event=EventTermCfg(func=event, mode="reset")), reset_env)
    reset_env.scene.reset = scene_reset
    reset_env.difficulty = -1.0
    reset_env.reset()
    assert calls == [("curriculum", 37, 37, 12.0), ("scene", 37, 37, 0.4), ("event", 37, 37, 0.4)]
    assert reset_env.extras["log"]["Episode_Reward/reward"] == 12.0


@pytest.mark.parametrize("with_events", [False, True])
def test_reset_initial_consumers_see_zero_episode_counters(reset_env, with_events):
    from agxcave.agxenvs.managers import EventManager, EventTermCfg
    from agxcave.agxenvs.managers.manager_base import ManagerTermBase

    seen = []

    def record(stage):
        seen.append((stage, reset_env.step_count, reset_env.episode_length_buf.item()))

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
        (stage, step, length)
        for stage, step, length in seen
        if not stage.endswith(".compute") and stage != "observation.reset"
    ]
    initial_computations = [(stage, step, length) for stage, step, length in seen if stage.endswith(".compute")]
    assert reset_callbacks
    assert all((step, length) == (37, 37) for _, step, length in reset_callbacks), seen
    # Observation reset now also computes the initial history sample.
    assert ("observation.reset", 0, 0) in seen
    assert [stage for stage, _, _ in initial_computations] == ["observation.compute", "reward.compute", "cost.compute"]
    assert all((step, length) == (0, 0) for _, step, length in initial_computations), seen
    assert reset_env.step_count == reset_env.episode_length_buf.item() == 0
    assert reset_env.total_step_count == 137
    assert reset_env._sim_step_count == 274

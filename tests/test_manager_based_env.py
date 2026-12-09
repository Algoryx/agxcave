from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

try:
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
    env.sim = object()
    env.app = object()
    env.root = object()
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


def test_viewer_close_releases_orbit_target_references():
    viewer = Viewer.__new__(Viewer)
    import agx
    from agxcave.agxenvs.ui.viewer import _OrbitSubmission

    viewer._last_orbit_submission = _OrbitSubmission(agx.Vec3(), agx.Vec3(), agx.Vec3(), agx.Vec3())
    viewer._tracked_orbit = None

    Viewer.close(viewer)

    assert viewer._last_orbit_submission is None


def test_step_scores_current_command_and_observes_next_command(reset_env):
    command = 1.0
    observed_commands: list[float] = []

    def update_command(dt):
        nonlocal command
        command = -1.0

    def observe_command():
        observed_commands.append(command)
        return {"policy": torch.tensor([command])}

    reset_env.cfg.sim.render_interval = 0
    reset_env._sim_ctx.step = lambda *, render: None
    reset_env.action_manager = SimpleNamespace(process_action=lambda action: None, apply_action=lambda: None)
    reset_env.reward_manager = SimpleNamespace(compute=lambda dt: command, _term_names=[])
    reset_env.command_manager = SimpleNamespace(compute=update_command)
    reset_env.observation_manager = SimpleNamespace(compute=observe_command)

    obs, reward, _, _, _ = reset_env.step(torch.zeros(1))

    assert reward == 1.0
    assert obs["policy"].item() == -1.0
    assert observed_commands == [-1.0]


def test_manager_based_env_reset_relaxes_after_events_before_initial_compute():
    calls: list[str] = []

    class Scene:
        scene_decorator = None
        sensors = {}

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
    env._pending_gymnasium_seed = None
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
    env.teleoperation_manager = None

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
    reset_env._sim_ctx.step = lambda *, render: None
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
    reset_env._sim_ctx.step = lambda *, render: None
    reset_env._sim_ctx.render = lambda: None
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

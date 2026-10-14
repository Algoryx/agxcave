from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

try:
    from agxCollide import Geometry
    from agxcave.agxenvs import ManagerBasedEnv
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
        def close(self):
            calls.append("scene.close")

    class SimCtx:
        def close(self):
            calls.append("sim_ctx.close")

    env: Any = ManagerBasedEnv.__new__(ManagerBasedEnv)
    env._closed = False
    env.scene = Scene()
    env.viewer = Viewer()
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

    ManagerBasedEnv.close(env)

    assert calls == ["viewer.close", "scene.close", "sim_ctx.close"]


def test_viewer_close_releases_orbit_target_references():
    viewer = Viewer.__new__(Viewer)
    viewer._orbit_marker = cast(Geometry, object())
    viewer._orbit_marker_node = object()

    Viewer.close(viewer)

    assert viewer._orbit_marker is None
    assert viewer._orbit_marker_node is None


def test_manager_based_env_reset_relaxes_after_events_before_initial_compute():
    calls: list[str] = []

    class Scene:
        scene_decorator = None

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

    class Curriculum(Manager):
        def compute(self):
            calls.append("curriculum.compute")

    class Observation(Manager):
        def compute(self):
            calls.append("observation.compute")
            return {"policy": torch.zeros(1)}

    class ScalarCompute(Manager):
        def compute(self, dt: float):
            calls.append(f"{self.name}.compute:{dt}")
            return 0.0

    env: Any = ManagerBasedEnv.__new__(ManagerBasedEnv)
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
    assert torch.equal(obs["policy"], torch.zeros(1))  # type: ignore[arg-type]
    assert info["extras"]["log"]["ResetRelaxation/steps"] == 2  # type: ignore[index]
    assert calls == [
        "scene.reset",
        "curriculum.compute",
        "command.reset",
        "curriculum.reset",
        "action.reset",
        "observation.reset",
        "reward.reset",
        "cost.reset",
        "termination.reset",
        "event.reset",
        "scene.post_reset_relaxation",
        "observation.compute",
        "reward.compute:0.0",
        "cost.compute:0.0",
    ]

import os
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import numpy as np
import pytest

if "AGX_DIR" not in os.environ:
    pytest.skip(
        "AGX Dynamics environment is not sourced; set AGX_DIR before running AgxCaveRobot tests.",
        allow_module_level=True,
    )

import agxRender
import gymnasium as gym

from agxcave.agxrl.lerobot import agxcave_robot


class FakeLeRobotDatasetMetadata:
    def __init__(self, repo_id, root):
        self.repo_id = repo_id
        self.root = root
        self.features = {
            "observation.images.first_person_view": {
                "dtype": "image",
                "shape": (3, 96, 96),
                "names": ["channels", "height", "width"],
            },
            "observation.images.over_the_shoulder_view": {
                "dtype": "image",
                "shape": (3, 96, 96),
                "names": ["channels", "height", "width"],
            },
            "observation.state": {
                "dtype": "float32",
                "shape": (2,),
                "names": ["joint_0", "joint_1"],
            },
            "action": {
                "dtype": "float32",
                "shape": (2,),
                "names": ["x", "y"],
            },
        }


def test_agxcave_robot_filters_input_and_output_features(monkeypatch):
    monkeypatch.setattr(agxcave_robot, "LeRobotDatasetMetadata", FakeLeRobotDatasetMetadata)

    robot = agxcave_robot.AgxCaveRobot(
        agxcave_robot.AgxCaveRobotConfig(
            id="agx_test",
            task="agxcave/test",
            dataset_id="agx/test",
            input_features=["observation.images.first_person_view", "observation.state"],
            output_features=["action"],
        )
    )

    assert set(robot.features) == {
        "observation.images.first_person_view",
        "observation.state",
        "action",
    }
    assert robot.action_names == ["x", "y"]


def test_agxcave_robot_observation_features_exclude_action_names(monkeypatch):
    monkeypatch.setattr(agxcave_robot, "LeRobotDatasetMetadata", FakeLeRobotDatasetMetadata)

    robot = agxcave_robot.AgxCaveRobot(
        agxcave_robot.AgxCaveRobotConfig(
            id="agx_test",
            task="agxcave/test",
            dataset_id="agx/test",
            input_features=["observation.state"],
            output_features=["action"],
        )
    )

    assert robot.observation_features == {"observation.state.joint_0": float, "observation.state.joint_1": float}
    assert robot.action_features == {"x": float, "y": float}


@pytest.mark.parametrize("auto_stepping", [False, True])
def test_render_wait_processes_viewer_events_without_advancing_physics(sim_ctx, auto_stepping):
    from agxcave.agxenvs import ManagerBasedEnv
    from agxcave.agxenvs.scene import InteractiveScene
    from agxcave.agxenvs.sim import SimulationContext

    class FrameApplication:
        def __init__(self):
            self.auto_stepping = auto_stepping
            self.render_calls = 0

        def getAutoStepping(self):
            return self.auto_stepping

        def setAutoStepping(self, enabled):
            self.auto_stepping = enabled

        def stepFrame(self):
            self.render_calls += 1
            if self.auto_stepping:
                sim_ctx.sim.stepForward()
            return True

    app = FrameApplication()
    context = SimulationContext.create_from_agx_env(sim_ctx.sim, cast(agxRender.Application, app))
    env = ManagerBasedEnv.__new__(ManagerBasedEnv)
    env._sim_ctx = context
    viewer = Mock()
    env.scene = cast(InteractiveScene, SimpleNamespace(viewer=viewer))
    robot = agxcave_robot.AgxCaveRobot(agxcave_robot.AgxCaveRobotConfig(task="test", policy_features={}))
    robot._env = gym.Wrapper(env)
    before = sim_ctx.sim.getTimeStamp()
    try:
        robot.render_wait()

        assert app.render_calls == 1
        viewer.prepare_render.assert_called_once_with()
        assert sim_ctx.sim.getTimeStamp() == before
        assert app.getAutoStepping() == auto_stepping
    finally:
        # The fixture owns the simulation and its close callchain.
        robot._env = None


def test_send_action_exposes_episode_end_without_resetting_environment():
    terminal_observation = {"state": np.array([1.0], dtype=np.float32)}

    class FakeEnv:
        def __init__(self):
            self.reset_calls = 0

        def step(self, action):
            np.testing.assert_allclose(action, [0.25])
            return terminal_observation, 2.0, True, False, {"terminal": True}

        def reset(self, *, seed=None):
            self.reset_calls += 1
            return {"state": np.array([0.0], dtype=np.float32)}, {}

    env = FakeEnv()
    robot = object.__new__(agxcave_robot.AgxCaveRobot)
    robot._is_connected = True
    robot._env = cast(gym.Env, env)
    robot._episode_index = 0
    robot.action_names = ["action"]
    robot.config = cast(agxcave_robot.AgxCaveRobotConfig, SimpleNamespace(seed=10))

    robot.send_action({"action": 0.25})

    assert env.reset_calls == 0
    assert robot.episode_index == 1
    assert robot.obs is terminal_observation
    assert robot.info == {"terminal": True}
    assert robot.last_reward == 2.0
    assert robot.last_terminated is True
    assert robot.last_truncated is False

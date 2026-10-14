from types import SimpleNamespace
from typing import Any

import pytest
import torch


@pytest.fixture
def reset_env():
    """Exercise the real reset orchestration without constructing a full task."""
    from agxcave.agxenvs import ManagerBasedEnv
    from agxcave.agxenvs.relaxation import ResetRelaxationResult

    class Manager:
        def reset(self):
            return {}

        def compute(self, dt=0.0):
            return 0.0

    class Observation:
        def reset(self):
            return {}

        def compute(self):
            return {"policy": torch.zeros(1)}

    class Scene:
        scene_decorator = None

        def reset(self):
            pass

        def post_reset_relaxation(self):
            return ResetRelaxationResult(steps=0, stable=True)

    env: Any = ManagerBasedEnv.__new__(ManagerBasedEnv)
    env._sim_ctx = SimpleNamespace(device=torch.device("cpu"))
    env.cfg = SimpleNamespace(sim=SimpleNamespace(dt=0.01), decimation=2)
    env.scene = Scene()
    env.extras = {}
    env.command_manager = Manager()
    env.curriculum_manager = None
    env.action_manager = Manager()
    env.observation_manager = Observation()
    env.reward_manager = None
    env.cost_manager = None
    env.event_manager = None
    env.termination_manager = None
    env.teleoperation_manager = None
    env.cost_buf = 0.0
    env.step_count = 37
    env.episode_length_buf = torch.tensor(37)
    env.total_step_count = 137
    env._sim_step_count = 274
    return env

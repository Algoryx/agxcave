from dataclasses import dataclass

import pytest
import torch

pytest.importorskip("agx", reason="AGX Dynamics bindings are required for task-space action tests.")

from agxcave.agxenvs.assets.Franka.franka_cfg import FRANKA_PANDA_CFG
from agxcave.agxenvs.assets.asset_cfg import AssetBaseCfg
from agxcave.agxenvs.mdp.actions.actions_cfg import TaskSpacePositionActionCfg
from agxcave.agxenvs.mdp.actions.task_space_actions import TaskSpacePositionAction
from agxcave.agxenvs.scene import InteractiveScene, InteractiveSceneCfg
from agxcave.agxenvs.utils.configclass import configclass


@dataclass
class _Env:
    scene: InteractiveScene
    device: str = "cpu"


@configclass
class _SceneCfg(InteractiveSceneCfg):
    robot: AssetBaseCfg = FRANKA_PANDA_CFG


@pytest.fixture()
def panda_action_env(simulation, application) -> _Env:
    scene = InteractiveScene(
        cfg=_SceneCfg(),
        sim=simulation,
        app=application,
        root=application.getSceneRoot(),
    )
    scene.reset()
    return _Env(scene=scene)


def test_task_space_position_action_absolute_mode_resolves_absolute_target(panda_action_env: _Env):
    action = TaskSpacePositionAction(
        TaskSpacePositionActionCfg(
            asset_name="robot",
            scale=1.0,
            relative_mode=False,
            method="ik",
        ),
        panda_action_env,
    )
    current_pos_b = [1.0, 2.0, 3.0]

    action.process_actions(torch.tensor([0.4, -0.2, 0.1], device=action.device))

    assert action._resolve_position_target_b(current_pos_b) == pytest.approx([0.4, -0.2, 0.1])


def test_task_space_position_action_relative_mode_resolves_delta_target(panda_action_env: _Env):
    action = TaskSpacePositionAction(
        TaskSpacePositionActionCfg(
            asset_name="robot",
            scale=1.0,
            relative_mode=True,
            method="ik",
        ),
        panda_action_env,
    )
    current_pos_b = [1.0, 2.0, 3.0]

    action.process_actions(torch.tensor([0.4, -0.2, 0.1], device=action.device))

    assert action._resolve_position_target_b(current_pos_b) == pytest.approx([1.4, 1.8, 3.1])


def test_task_space_position_action_unsupported_method_raises(panda_action_env: _Env):
    with pytest.raises(NotImplementedError, match="not implemented yet"):
        TaskSpacePositionAction(
            TaskSpacePositionActionCfg(
                asset_name="robot",
                scale=1.0,
                relative_mode=False,
                method="differential_ik",
            ),
            panda_action_env,
        )

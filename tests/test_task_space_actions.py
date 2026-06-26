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


def test_task_space_position_action_apply_actions_emits_mapped_ik_targets(
    panda_action_env: _Env, monkeypatch: pytest.MonkeyPatch
):
    action = TaskSpacePositionAction(
        TaskSpacePositionActionCfg(
            asset_name="robot",
            scale=1.0,
            relative_mode=True,
            method="ik",
        ),
        panda_action_env,
    )
    q_current = action._get_current_q()
    ee_rot_current = (0.0, 0.0, 0.0, 1.0)
    ee_pos_current = (0.5, -0.25, 0.1)
    q_candidate = [q + 0.05 for q in q_current]
    captured: dict[str, object] = {}

    def _fake_fk_b(q):
        captured["fk_q"] = list(q)
        return ee_rot_current, ee_pos_current

    def _fake_ik_b(*, q_current, p_target, rot_target):
        captured["ik_q_current"] = list(q_current)
        captured["ik_p_target"] = list(p_target)
        captured["ik_rot_target"] = tuple(rot_target)
        return q_candidate

    def _fake_set_joint_position_target(target):
        captured["joint_target"] = target

    monkeypatch.setattr(action._chain, "compute_FK_b", _fake_fk_b)
    monkeypatch.setattr(action._chain, "compute_IK_b", _fake_ik_b)
    monkeypatch.setattr(action._asset, "set_joint_position_target", _fake_set_joint_position_target)

    action.process_actions(torch.tensor([0.02, -0.01, 0.03], device=action.device))
    action.apply_actions()

    assert captured["fk_q"] == pytest.approx(q_current)
    assert captured["ik_q_current"] == pytest.approx(q_current)
    assert captured["ik_p_target"] == pytest.approx([0.52, -0.26, 0.13])
    assert captured["ik_rot_target"] == ee_rot_current
    assert captured["joint_target"] == {
        jname: action._joints[jname].affine.map(v) for jname, v in zip(action._joints, q_candidate, strict=True)
    }


def test_task_space_position_action_apply_actions_falls_back_to_current_q_when_ik_fails(
    panda_action_env: _Env, monkeypatch: pytest.MonkeyPatch
):
    action = TaskSpacePositionAction(
        TaskSpacePositionActionCfg(
            asset_name="robot",
            scale=1.0,
            relative_mode=False,
            method="ik",
        ),
        panda_action_env,
    )
    q_current = action._get_current_q()
    captured: dict[str, object] = {}

    def _fake_fk_b(q):
        captured["fk_q"] = list(q)
        return (0.0, 0.0, 0.0, 1.0), (0.1, 0.2, 0.3)

    def _fake_ik_b(*, q_current, p_target, rot_target):
        captured["ik_q_current"] = list(q_current)
        captured["ik_p_target"] = list(p_target)
        captured["ik_rot_target"] = tuple(rot_target)
        return None

    def _fake_set_joint_position_target(target):
        captured["joint_target"] = target

    monkeypatch.setattr(action._chain, "compute_FK_b", _fake_fk_b)
    monkeypatch.setattr(action._chain, "compute_IK_b", _fake_ik_b)
    monkeypatch.setattr(action._asset, "set_joint_position_target", _fake_set_joint_position_target)

    action.process_actions(torch.tensor([0.4, -0.2, 0.1], device=action.device))
    action.apply_actions()

    assert captured["fk_q"] == pytest.approx(q_current)
    assert captured["ik_q_current"] == pytest.approx(q_current)
    assert captured["ik_p_target"] == pytest.approx([0.4, -0.2, 0.1])
    assert captured["ik_rot_target"] == (0.0, 0.0, 0.0, 1.0)
    assert captured["joint_target"] == {
        jname: action._joints[jname].affine.map(v) for jname, v in zip(action._joints, q_current, strict=True)
    }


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

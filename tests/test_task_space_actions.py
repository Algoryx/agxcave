import math
from collections.abc import Generator
from dataclasses import dataclass, replace
from typing import Any, cast

import agx
import numpy as np
import pytest
import torch

from gpu_test_support import require_gpu

pytest.importorskip("agx", reason="AGX Dynamics bindings are required for task-space action tests.")

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.assets.asset_cfg import AssetBaseCfg
from agxcave.agxenvs.assets.Franka.franka import FRANKA_PANDA_CFG
from agxcave.agxenvs.assets.GoFa.gofa import GOFA_5_SCHUNK_EGPC_FINGER2_VEL_CTRL_CFG
from agxcave.agxenvs.assets.kinematic_chain_cfg import KinematicChainCfg
from agxcave.agxenvs.common import ViewerCfg
from agxcave.agxenvs.managers.action_manager import ActionAcceptance
from agxcave.agxenvs.mdp.actions.actions_cfg import (
    BoomTipPositionActionCfg,
    BoomTipVelocityActionCfg,
    TaskSpaceLinearVelocityActionCfg,
    TaskSpacePoseActionCfg,
    TaskSpacePositionActionCfg,
    TaskSpaceTwistActionCfg,
)
from agxcave.agxenvs.mdp.actions.ik_methods_cfg import (
    BoomTipIKMethodCfg,
    DifferentialIKMethodCfg,
    PositionIKMethodCfg,
)
from agxcave.agxenvs.mdp.actions.task_space_actions import (
    TaskSpaceLinearVelocityAction,
    TaskSpacePoseAction,
    TaskSpacePositionAction,
    TaskSpaceTwistAction,
)
from agxcave.agxenvs.scene import InteractiveScene, InteractiveSceneCfg
from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.sim.simulation_cfg import SimulationCfg
from agxcave.agxenvs.ui import Viewer
from agxcave.agxenvs.utils import agx_math
from agxcave.agxenvs.utils.cleanup import CleanupStack
from agxcave.agxenvs.utils.configclass import configclass


@dataclass
class _Env:
    scene: InteractiveScene
    device: str = "cpu"


@dataclass
class _RuntimeEnv(_Env):
    sim_ctx: SimulationContext | None = None
    render: bool = False
    viewer: Viewer | None = None


@pytest.mark.parametrize(
    ("cfg_type", "method"),
    [
        (TaskSpacePoseActionCfg, BoomTipIKMethodCfg()),
        (TaskSpaceTwistActionCfg, PositionIKMethodCfg()),
        (BoomTipPositionActionCfg, DifferentialIKMethodCfg()),
        (BoomTipVelocityActionCfg, DifferentialIKMethodCfg()),
    ],
)
def test_task_space_actions_reject_incompatible_methods(cfg_type, method):
    with pytest.raises(ValueError, match="does not support IK objective"):
        cfg_type(
            asset_name="robot",
            chain_name="arm",
            method=method,
        )


@configclass
class _SceneCfg(InteractiveSceneCfg):
    robot: AssetBaseCfg = FRANKA_PANDA_CFG


@configclass
class _MultiChainSceneCfg(InteractiveSceneCfg):
    robot: AssetBaseCfg = replace(
        FRANKA_PANDA_CFG,
        kinematic_chains={
            "primary": KinematicChainCfg(
                base_body="panda_link0",
                end_body="panda_hand",
                ee_frame_name="panda_hand.ee_frame",
            ),
            "secondary": KinematicChainCfg(
                base_body="panda_link0",
                end_body="panda_hand",
                ee_frame_name="panda_hand.ee_frame",
            ),
        },
    )


@configclass
class _GoFaVelocitySceneCfg(InteractiveSceneCfg):
    robot: AssetBaseCfg = GOFA_5_SCHUNK_EGPC_FINGER2_VEL_CTRL_CFG


_TEST_VIEWER_CFG = ViewerCfg(
    eye=(1.6, -1.8, 1.2),
    center=(0.45, 0.0, 0.45),
    up=(0.0, 0.0, 1.0),
)


@pytest.fixture()
def multi_chain_panda_action_env(sim_ctx) -> Generator[ManagerBasedEnv, None, None]:
    with CleanupStack() as cleanup:
        scene = InteractiveScene(cfg=_MultiChainSceneCfg(), sim_ctx=sim_ctx)
        cleanup.callback(scene.close)
        scene.reset()
        yield cast(ManagerBasedEnv, _Env(scene=scene))


@pytest.fixture()
def panda_action_runtime_env(request) -> Generator[ManagerBasedEnv, None, None]:
    render = request.config.getoption("--view-agx")
    if render:
        require_gpu(request.session)
    with CleanupStack() as cleanup:
        sim_ctx = SimulationContext(
            SimulationCfg(headless=not render, render_interval=1 if render else 0),
            agx_args=None,
        )
        cleanup.callback(sim_ctx.close)
        scene_cfg = _SceneCfg()
        scene_cfg.viewer = _TEST_VIEWER_CFG
        scene = InteractiveScene(cfg=scene_cfg, sim_ctx=sim_ctx)
        cleanup.callback(scene.close)
        scene.reset()
        viewer = scene.viewer
        yield cast(ManagerBasedEnv, _RuntimeEnv(scene=scene, sim_ctx=sim_ctx, render=render, viewer=viewer))


@pytest.fixture()
def gofa_velocity_action_runtime_env(request) -> Generator[ManagerBasedEnv, None, None]:
    render = request.config.getoption("--view-agx")
    if render:
        require_gpu(request.session)
    with CleanupStack() as cleanup:
        sim_ctx = SimulationContext(
            SimulationCfg(headless=not render, render_interval=1 if render else 0),
            agx_args=None,
        )
        cleanup.callback(sim_ctx.close)
        scene_cfg = _GoFaVelocitySceneCfg()
        scene_cfg.viewer = _TEST_VIEWER_CFG
        scene = InteractiveScene(cfg=scene_cfg, sim_ctx=sim_ctx)
        cleanup.callback(scene.close)
        scene.reset()
        viewer = scene.viewer
        yield cast(ManagerBasedEnv, _RuntimeEnv(scene=scene, sim_ctx=sim_ctx, render=render, viewer=viewer))


@pytest.mark.parametrize("fixture_name", ["panda_action_runtime_env", "gofa_velocity_action_runtime_env"])
@pytest.mark.parametrize("stage", ["construction", "reset", "cleanup"])
def test_runtime_action_fixture_releases_context_after_failed_setup(request, monkeypatch, fixture_name, stage):
    calls: list[str] = []
    scene_close = InteractiveScene.close
    context_close = SimulationContext.close
    setup_error = RuntimeError("fixture setup failed")
    cleanup_error = ValueError("fixture cleanup failed")

    def fail_construction(scene, cfg, sim_ctx):
        raise setup_error

    def fail_reset(scene):
        raise setup_error

    def close_scene(scene):
        calls.append("scene")
        scene_close(scene)
        if stage == "cleanup":
            raise cleanup_error

    def close_context(context):
        calls.append("context")
        context_close(context)

    monkeypatch.setattr(InteractiveScene, "close", close_scene)
    monkeypatch.setattr(SimulationContext, "close", close_context)
    if stage == "construction":
        monkeypatch.setattr(InteractiveScene, "__init__", fail_construction)
    else:
        monkeypatch.setattr(InteractiveScene, "reset", fail_reset)

    try:
        expected_error = cleanup_error if stage == "cleanup" else setup_error
        with pytest.raises(type(expected_error)) as error:
            request.getfixturevalue(fixture_name)

        assert error.value is expected_error
        if stage == "cleanup":
            assert cleanup_error.__context__ is setup_error
        assert calls == (["context"] if stage == "construction" else ["scene", "context"])
        assert SimulationContext._singleton is None
    finally:
        # Recover from a regression that skips context cleanup, without retrying an attempted native cleanup.
        if "context" not in calls and SimulationContext._singleton is not None:
            context_close(SimulationContext._singleton)


def _quat_is_close(actual: agx.Quat, expected: agx.Quat, tol: float) -> bool:
    actual_xyzw = tuple(cast(Any, actual))
    expected_xyzw = tuple(cast(Any, expected))
    same_sign_error = max(abs(a - e) for a, e in zip(actual_xyzw, expected_xyzw, strict=True))
    flipped_sign_error = max(abs(a + e) for a, e in zip(actual_xyzw, expected_xyzw, strict=True))
    return min(same_sign_error, flipped_sign_error) <= tol


def test_task_space_action_resolves_configured_named_chain(multi_chain_panda_action_env: ManagerBasedEnv):
    action = TaskSpacePositionAction(
        TaskSpacePositionActionCfg(
            asset_name="robot",
            chain_name="secondary",
            scale=1.0,
            use_relative_targets=True,
            method=PositionIKMethodCfg(),
        ),
        multi_chain_panda_action_env,
    )

    robot = multi_chain_panda_action_env.scene.articulations["robot"]
    assert action._chain is robot.kinematic_chains["secondary"]


def test_task_space_position_action_absolute_mode_resolves_absolute_target(panda_action_env: ManagerBasedEnv):
    action = TaskSpacePositionAction(
        TaskSpacePositionActionCfg(
            asset_name="robot",
            chain_name="arm",
            scale=1.0,
            use_relative_targets=False,
            method=PositionIKMethodCfg(),
        ),
        panda_action_env,
    )
    current_pos_b = agx.Vec3(1.0, 2.0, 3.0)

    action.process_actions(torch.tensor([0.4, -0.2, 0.1], device=action.device))

    assert tuple(cast(Any, action._resolve_position_target_b(current_pos_b))) == pytest.approx([0.4, -0.2, 0.1])


def test_task_space_position_action_relative_targets_resolve_base_frame_delta_target(
    panda_action_env: ManagerBasedEnv,
):
    action = TaskSpacePositionAction(
        TaskSpacePositionActionCfg(
            asset_name="robot",
            chain_name="arm",
            scale=1.0,
            use_relative_targets=True,
            method=PositionIKMethodCfg(),
        ),
        panda_action_env,
    )
    current_pos_b = agx.Vec3(1.0, 2.0, 3.0)

    action.process_actions(torch.tensor([0.4, -0.2, 0.1], device=action.device))

    assert tuple(cast(Any, action._resolve_position_target_b(current_pos_b))) == pytest.approx([1.4, 1.8, 3.1])


@pytest.mark.parametrize("candidate", [[0.0], None])
def test_task_space_action_reset_clears_acceptance(
    panda_action_env: ManagerBasedEnv,
    candidate: list[float] | None,
):
    action = TaskSpacePositionAction(
        TaskSpacePositionActionCfg(
            asset_name="robot",
            chain_name="arm",
            scale=1.0,
            use_relative_targets=True,
            method=PositionIKMethodCfg(),
        ),
        panda_action_env,
    )
    action._record_ik_result(candidate)
    assert action.action_was_accepted != ActionAcceptance.NOT_EVALUATED

    action.reset()

    assert action.action_was_accepted == ActionAcceptance.NOT_EVALUATED


def test_task_space_position_action_apply_actions_emits_mapped_ik_targets(
    panda_action_env: ManagerBasedEnv, monkeypatch: pytest.MonkeyPatch
):
    action = TaskSpacePositionAction(
        TaskSpacePositionActionCfg(
            asset_name="robot",
            chain_name="arm",
            scale=1.0,
            use_relative_targets=True,
            method=PositionIKMethodCfg(),
        ),
        panda_action_env,
    )
    q_current = action._get_current_q()
    ee_rot_current = agx_math.quat_from_angle_axis(agx.Vec3(0.0, 0.0, 0.5 * math.pi))
    ee_pos_current = agx.Vec3(0.5, -0.25, 0.1)
    q_candidate = [q + 0.05 for q in q_current]
    captured: dict[str, object] = {}

    def _fake_fk_b(q):
        captured["fk_q"] = list(q)
        return ee_rot_current, ee_pos_current

    def _fake_ik_b(*, q_current, target_pose):
        rot_target, p_target = target_pose
        captured["ik_q_current"] = list(q_current)
        captured["ik_p_target"] = list(cast(Any, p_target))
        captured["ik_rot_target"] = tuple(cast(Any, rot_target))
        return q_candidate

    def _fake_set_joint_position_target(target):
        captured["joint_target"] = target

    monkeypatch.setattr(action._chain, "compute_FK_b", _fake_fk_b)
    monkeypatch.setattr(action._chain, "compute_IK_b", _fake_ik_b)
    monkeypatch.setattr(action._asset, "set_joint_position_target", _fake_set_joint_position_target)

    action.process_actions(torch.tensor([0.02, -0.01, 0.03], device=action.device))
    assert action.action_was_accepted == ActionAcceptance.NOT_EVALUATED
    action.apply_actions()

    assert action.action_was_accepted == ActionAcceptance.ACCEPTED
    assert captured["fk_q"] == pytest.approx(q_current)
    assert captured["ik_q_current"] == pytest.approx(q_current)
    assert captured["ik_p_target"] == pytest.approx([0.52, -0.26, 0.13])
    assert captured["ik_rot_target"] == tuple(cast(Any, ee_rot_current))
    assert captured["joint_target"] == {
        jname: action._joints[jname].affine.map_position(v)
        for jname, v in zip(action._joints, q_candidate, strict=True)
    }


def test_task_space_position_action_apply_actions_falls_back_to_current_q_when_ik_fails(
    panda_action_env: ManagerBasedEnv, monkeypatch: pytest.MonkeyPatch
):
    action = TaskSpacePositionAction(
        TaskSpacePositionActionCfg(
            asset_name="robot",
            chain_name="arm",
            scale=1.0,
            use_relative_targets=False,
            method=PositionIKMethodCfg(),
        ),
        panda_action_env,
    )
    q_current = action._get_current_q()
    captured: dict[str, object] = {}

    def _fake_fk_b(q):
        captured["fk_q"] = list(q)
        return agx.Quat(), agx.Vec3(0.1, 0.2, 0.3)

    def _fake_ik_b(*, q_current, target_pose):
        rot_target, p_target = target_pose
        captured["ik_q_current"] = list(q_current)
        captured["ik_p_target"] = list(cast(Any, p_target))
        captured["ik_rot_target"] = tuple(cast(Any, rot_target))

    def _fake_set_joint_position_target(target):
        captured["joint_target"] = target

    monkeypatch.setattr(action._chain, "compute_FK_b", _fake_fk_b)
    monkeypatch.setattr(action._chain, "compute_IK_b", _fake_ik_b)
    monkeypatch.setattr(action._asset, "set_joint_position_target", _fake_set_joint_position_target)

    action.process_actions(torch.tensor([0.4, -0.2, 0.1], device=action.device))
    assert action.action_was_accepted == ActionAcceptance.NOT_EVALUATED
    action.apply_actions()

    assert action.action_was_accepted == ActionAcceptance.REJECTED
    assert captured["fk_q"] == pytest.approx(q_current)
    assert captured["ik_q_current"] == pytest.approx(q_current)
    assert captured["ik_p_target"] == pytest.approx([0.4, -0.2, 0.1])
    assert captured["ik_rot_target"] == tuple(cast(Any, agx.Quat()))
    assert captured["joint_target"] == {
        jname: action._joints[jname].affine.map_position(v) for jname, v in zip(action._joints, q_current, strict=True)
    }


@pytest.mark.parametrize(
    ("use_relative_targets", "expected_p_target"),
    [(True, [0.52, -0.26, 0.13]), (False, [0.02, -0.01, 0.03])],
)
def test_task_space_position_action_uses_differential_ik_and_falls_back_when_it_fails(
    panda_action_env: ManagerBasedEnv,
    monkeypatch: pytest.MonkeyPatch,
    use_relative_targets: bool,
    expected_p_target: list[float],
):
    differential_ik_cfg = DifferentialIKMethodCfg(solver="damped_least_squares", damping_coefficient=0.02)
    action = TaskSpacePositionAction(
        TaskSpacePositionActionCfg(
            asset_name="robot",
            chain_name="arm",
            scale=1.0,
            use_relative_targets=use_relative_targets,
            method=differential_ik_cfg,
        ),
        panda_action_env,
    )
    q_current = action._get_current_q()
    ee_rot_current = agx_math.quat_from_angle_axis(agx.Vec3(0.0, 0.0, 0.5 * math.pi))
    ee_pos_current = agx.Vec3(0.5, -0.25, 0.1)
    captured: dict[str, object] = {}

    def _fake_fk_b(q):
        captured["fk_q"] = list(q)
        return ee_rot_current, ee_pos_current

    def _fake_solve(*, q_current, target):
        captured["q_current"] = list(q_current)
        captured["target"] = target
        return None

    def _fake_set_joint_position_target(target):
        captured["joint_target"] = target

    monkeypatch.setattr(action._chain, "compute_FK_b", _fake_fk_b)
    monkeypatch.setattr(action._ik_method, "compute_joint_targets", _fake_solve)
    monkeypatch.setattr(action._asset, "set_joint_position_target", _fake_set_joint_position_target)

    action.process_actions(torch.tensor([0.02, -0.01, 0.03], device=action.device))
    action.apply_actions()

    assert action.action_was_accepted == ActionAcceptance.REJECTED
    assert captured["fk_q"] == pytest.approx(q_current)
    assert captured["q_current"] == pytest.approx(q_current)
    target_rot, target_pos = cast(Any, captured["target"])
    assert tuple(target_pos) == pytest.approx(expected_p_target)
    assert tuple(target_rot) == tuple(cast(Any, ee_rot_current))
    assert captured["joint_target"] == {
        jname: action._joints[jname].affine.map_position(v) for jname, v in zip(action._joints, q_current, strict=True)
    }


def test_task_space_pose_action_absolute_mode_resolves_angle_axis_target(panda_action_env: ManagerBasedEnv):
    action = TaskSpacePoseAction(
        TaskSpacePoseActionCfg(
            asset_name="robot",
            chain_name="arm",
            scale=1.0,
            use_relative_targets=False,
            method=PositionIKMethodCfg(),
        ),
        panda_action_env,
    )

    action.process_actions(torch.tensor([0.0, 0.0, 0.0, 0.1, 0.1, 0.0], device=action.device))

    rot_target = action._resolve_rotation_target_b(agx.Quat())

    assert tuple(cast(Any, rot_target)) == pytest.approx(
        tuple(cast(Any, agx_math.quat_from_angle_axis(agx.Vec3(0.1, 0.1, 0.0)))),
        abs=1e-9,
    )


def test_task_space_pose_action_relative_targets_left_multiply_rotation_delta(
    panda_action_env: ManagerBasedEnv,
):
    action = TaskSpacePoseAction(
        TaskSpacePoseActionCfg(
            asset_name="robot",
            chain_name="arm",
            scale=1.0,
            use_relative_targets=True,
            method=PositionIKMethodCfg(),
        ),
        panda_action_env,
    )
    current_rot = agx_math.quat_from_angle_axis(agx.Vec3(0.0, 0.0, 0.2))

    action.process_actions(torch.tensor([0.0, 0.0, 0.0, 0.1, 0.1, 0.0], device=action.device))

    rot_target = action._resolve_rotation_target_b(current_rot)
    expected = agx_math.quat_from_angle_axis(agx.Vec3(0.1, 0.1, 0.0)) * current_rot

    assert tuple(cast(Any, rot_target)) == pytest.approx(tuple(cast(Any, expected)), abs=1e-9)


def test_task_space_pose_action_apply_actions_emits_quaternion_rotation_target(
    panda_action_env: ManagerBasedEnv, monkeypatch: pytest.MonkeyPatch
):
    action = TaskSpacePoseAction(
        TaskSpacePoseActionCfg(
            asset_name="robot",
            chain_name="arm",
            scale=1.0,
            use_relative_targets=True,
            method=PositionIKMethodCfg(),
        ),
        panda_action_env,
    )
    q_current = action._get_current_q()
    ee_rot_current = agx_math.quat_from_angle_axis(agx.Vec3(0.0, 0.0, 0.2))
    ee_pos_current = agx.Vec3(0.5, -0.25, 0.1)
    q_candidate = [q + 0.05 for q in q_current]
    captured: dict[str, object] = {}

    def _fake_fk_b(q):
        captured["fk_q"] = list(q)
        return ee_rot_current, ee_pos_current

    def _fake_ik_b(*, q_current, target_pose):
        rot_target, p_target = target_pose
        captured["ik_q_current"] = list(q_current)
        captured["ik_p_target"] = list(cast(Any, p_target))
        captured["ik_rot_target"] = tuple(cast(Any, rot_target))
        return q_candidate

    def _fake_set_joint_position_target(target):
        captured["joint_target"] = target

    monkeypatch.setattr(action._chain, "compute_FK_b", _fake_fk_b)
    monkeypatch.setattr(action._chain, "compute_IK_b", _fake_ik_b)
    monkeypatch.setattr(action._asset, "set_joint_position_target", _fake_set_joint_position_target)

    action.process_actions(torch.tensor([0.02, -0.01, 0.03, 0.1, 0.1, 0.0], device=action.device))
    action.apply_actions()

    expected_rot = agx_math.quat_from_angle_axis(agx.Vec3(0.1, 0.1, 0.0)) * ee_rot_current

    assert captured["fk_q"] == pytest.approx(q_current)
    assert captured["ik_q_current"] == pytest.approx(q_current)
    assert captured["ik_p_target"] == pytest.approx([0.52, -0.26, 0.13])
    assert captured["ik_rot_target"] == pytest.approx(tuple(cast(Any, expected_rot)), abs=1e-9)
    assert captured["joint_target"] == {
        jname: action._joints[jname].affine.map_position(v)
        for jname, v in zip(action._joints, q_candidate, strict=True)
    }


@pytest.mark.parametrize(
    ("use_relative_targets", "expected_p_target"),
    [(True, [0.52, -0.26, 0.13]), (False, [0.02, -0.01, 0.03])],
)
def test_task_space_pose_action_uses_differential_ik(
    panda_action_env: ManagerBasedEnv,
    monkeypatch: pytest.MonkeyPatch,
    use_relative_targets: bool,
    expected_p_target: list[float],
):
    differential_ik_cfg = DifferentialIKMethodCfg(solver="damped_least_squares", damping_coefficient=0.02)
    action = TaskSpacePoseAction(
        TaskSpacePoseActionCfg(
            asset_name="robot",
            chain_name="arm",
            scale=1.0,
            use_relative_targets=use_relative_targets,
            method=differential_ik_cfg,
        ),
        panda_action_env,
    )
    q_current = action._get_current_q()
    ee_rot_current = agx_math.quat_from_angle_axis(agx.Vec3(0.0, 0.0, 0.2))
    ee_pos_current = agx.Vec3(0.5, -0.25, 0.1)
    q_candidate = [q + 0.05 for q in q_current]
    captured: dict[str, object] = {}

    def _fake_fk_b(q):
        captured["fk_q"] = list(q)
        return ee_rot_current, ee_pos_current

    def _fake_solve(*, q_current, target):
        captured["q_current"] = list(q_current)
        captured["target"] = target
        return q_candidate

    def _fake_set_joint_position_target(target):
        captured["joint_target"] = target

    monkeypatch.setattr(action._chain, "compute_FK_b", _fake_fk_b)
    monkeypatch.setattr(action._ik_method, "compute_joint_targets", _fake_solve)
    monkeypatch.setattr(action._asset, "set_joint_position_target", _fake_set_joint_position_target)

    action.process_actions(torch.tensor([0.02, -0.01, 0.03, 0.1, 0.1, 0.0], device=action.device))
    action.apply_actions()

    rotation_delta = agx_math.quat_from_angle_axis(agx.Vec3(0.1, 0.1, 0.0))
    expected_rot = rotation_delta * ee_rot_current if use_relative_targets else rotation_delta

    assert action.action_was_accepted == ActionAcceptance.ACCEPTED
    assert captured["fk_q"] == pytest.approx(q_current)
    assert captured["q_current"] == pytest.approx(q_current)
    target_rot, target_pos = cast(Any, captured["target"])
    assert tuple(target_pos) == pytest.approx(expected_p_target)
    assert tuple(target_rot) == pytest.approx(tuple(cast(Any, expected_rot)), abs=1e-9)
    assert captured["joint_target"] == {
        jname: action._joints[jname].affine.map_position(v)
        for jname, v in zip(action._joints, q_candidate, strict=True)
    }


@pytest.mark.parametrize(
    ("action_type", "cfg_type", "command", "expected_twist"),
    [
        (
            TaskSpaceLinearVelocityAction,
            TaskSpaceLinearVelocityActionCfg,
            [0.02, -0.01, 0.03],
            [0.02, -0.01, 0.03, 0.0, 0.0, 0.0],
        ),
        (
            TaskSpaceTwistAction,
            TaskSpaceTwistActionCfg,
            [0.02, -0.01, 0.03, 0.1, -0.2, 0.3],
            [0.02, -0.01, 0.03, 0.1, -0.2, 0.3],
        ),
    ],
)
def test_task_space_velocity_actions_apply_joint_velocity_targets(
    panda_action_env: ManagerBasedEnv,
    monkeypatch: pytest.MonkeyPatch,
    action_type,
    cfg_type,
    command: list[float],
    expected_twist: list[float],
):
    action = action_type(
        cfg_type(
            asset_name="robot",
            chain_name="arm",
            scale=1.0,
        ),
        panda_action_env,
    )
    q_current = action._get_current_q()
    q_candidate = [0.1 * (index + 1) for index in range(len(q_current))]
    captured: dict[str, object] = {}

    def _fake_solve(*, q_current, target):
        captured["q_current"] = list(q_current)
        captured["target"] = target
        return q_candidate

    def _fake_set_joint_velocity_target(target):
        captured["joint_target"] = target

    monkeypatch.setattr(
        action._ik_method,
        "compute_joint_targets",
        _fake_solve,
    )
    monkeypatch.setattr(action._asset, "set_joint_velocity_target", _fake_set_joint_velocity_target)

    action.process_actions(torch.tensor(command, device=action.device))
    action.apply_actions()

    assert action.action_was_accepted == ActionAcceptance.ACCEPTED
    assert captured["q_current"] == pytest.approx(q_current)
    linear_velocity, angular_velocity = cast(Any, captured["target"])
    assert [*linear_velocity, *angular_velocity] == pytest.approx(expected_twist)
    assert captured["joint_target"] == {
        jname: action._joints[jname].affine.map_velocity(value)
        for jname, value in zip(action._joints, q_candidate, strict=True)
    }


@pytest.mark.parametrize(
    "cfg_type,command",
    [
        (TaskSpaceLinearVelocityActionCfg, [0.02, -0.01, 0.03]),
        (TaskSpaceTwistActionCfg, [0.02, -0.01, 0.03, 0.1, -0.2, 0.3]),
    ],
)
@pytest.mark.parametrize("affine_scale", [1.0, 2.0, -2.0])
@pytest.mark.parametrize("affine_offset", [0.0, 1.0])
def test_task_space_velocity_actions_preserve_joint_speed_with_affine_scaling(
    gofa_velocity_action_runtime_env, monkeypatch, cfg_type, command, affine_scale, affine_offset
):
    cfg = cfg_type(asset_name="robot", chain_name="arm", scale=1.0)
    action = cfg.class_type(cfg, gofa_velocity_action_runtime_env)
    joint = action._asset.joint_interface.joints["joint_1"]
    controller = action._asset.joint_interface.controllers["joint_1"]
    command_tensor = torch.tensor(command, device=action.device)

    action.process_actions(command_tensor)
    action.apply_actions()
    assert action.action_was_accepted == ActionAcceptance.ACCEPTED
    native_velocity = controller.compute()
    assert abs(native_velocity) > 1e-6

    # Changing only the interface coordinate scale must preserve actuator output.
    monkeypatch.setattr(joint.affine, "scale", affine_scale)
    monkeypatch.setattr(joint.affine, "offset", affine_offset)
    action.process_actions(command_tensor)
    action.apply_actions()
    assert action.action_was_accepted == ActionAcceptance.ACCEPTED
    assert controller.compute() == pytest.approx(native_velocity)


@pytest.mark.parametrize(
    ("action_type", "cfg_type", "command"),
    [
        (TaskSpaceLinearVelocityAction, TaskSpaceLinearVelocityActionCfg, [0.02, -0.01, 0.03]),
        (TaskSpaceTwistAction, TaskSpaceTwistActionCfg, [0.02, -0.01, 0.03, 0.1, -0.2, 0.3]),
    ],
)
def test_task_space_velocity_actions_command_zero_velocity_when_ik_fails(
    panda_action_env: ManagerBasedEnv,
    monkeypatch: pytest.MonkeyPatch,
    action_type,
    cfg_type,
    command: list[float],
):
    action = action_type(cfg_type(asset_name="robot", chain_name="arm", scale=1.0), panda_action_env)
    captured: dict[str, object] = {}

    def _fake_solve(*, q_current, target):
        captured["q_current"] = list(q_current)
        captured["target"] = target
        return None

    def _fake_set_joint_velocity_target(target):
        captured["joint_target"] = target

    monkeypatch.setattr(
        action._ik_method,
        "compute_joint_targets",
        _fake_solve,
    )
    monkeypatch.setattr(action._asset, "set_joint_velocity_target", _fake_set_joint_velocity_target)

    action.process_actions(torch.tensor(command, device=action.device))
    action.apply_actions()

    assert action.action_was_accepted == ActionAcceptance.REJECTED
    assert captured["joint_target"] == dict.fromkeys(action.joint_names, 0.0)


def test_task_space_pose_action_reaches_relative_target_in_sim(panda_action_runtime_env: ManagerBasedEnv):
    runtime_env = cast(_RuntimeEnv, panda_action_runtime_env)
    assert runtime_env.sim_ctx is not None
    action = TaskSpacePoseAction(
        TaskSpacePoseActionCfg(
            asset_name="robot",
            chain_name="arm",
            scale=1.0,
            use_relative_targets=True,
            method=PositionIKMethodCfg(),
        ),
        panda_action_runtime_env,
    )
    q_current = action._get_current_q()
    ee_rot_current, ee_pos_current = action._chain.compute_FK_b(q=q_current)

    action.process_actions(torch.tensor([0.03, -0.04, 0.05, 0.08, -0.06, 0.04], device=action.device))
    expected_pos = action._resolve_position_target_b(ee_pos_current)
    expected_rot = action._resolve_rotation_target_b(ee_rot_current)

    action.apply_actions()

    for _ in range(180):
        runtime_env.sim_ctx.step(render=runtime_env.render, viewer=runtime_env.viewer)

    q_final = action._get_current_q()
    ee_rot_final, ee_pos_final = action._chain.compute_FK_b(q=q_final)

    assert tuple(cast(Any, ee_pos_final)) == pytest.approx(tuple(cast(Any, expected_pos)), abs=2e-2)
    assert _quat_is_close(ee_rot_final, expected_rot, tol=2e-2)


def test_task_space_twist_action_follows_twist_in_sim(gofa_velocity_action_runtime_env: ManagerBasedEnv):
    runtime_env = cast(_RuntimeEnv, gofa_velocity_action_runtime_env)
    assert runtime_env.sim_ctx is not None
    action = TaskSpaceTwistAction(
        TaskSpaceTwistActionCfg(
            asset_name="robot",
            chain_name="arm",
            scale=1.0,
        ),
        gofa_velocity_action_runtime_env,
    )
    q_current = action._get_current_q()
    ee_rot_current, ee_pos_current = action._chain.compute_FK_b(q=q_current)
    target_twist = [0.03, 0.0, 0.0, 0.0, 0.0, 0.01]

    action.process_actions(torch.tensor(target_twist, device=action.device))
    for _ in range(180):
        action.apply_actions()
        runtime_env.sim_ctx.step(render=runtime_env.render, viewer=runtime_env.viewer)

    q_final = action._get_current_q()
    ee_rot_final, ee_pos_final = action._chain.compute_FK_b(q=q_final)
    duration = 180 * runtime_env.sim_ctx.dt
    expected_rot = agx_math.quat_from_angle_axis(agx.Vec3(*target_twist[3:]) * duration) * ee_rot_current

    assert action.action_was_accepted == ActionAcceptance.ACCEPTED
    assert ee_pos_final.x() == pytest.approx(ee_pos_current.x() + target_twist[0] * duration, abs=2e-2)
    assert _quat_is_close(ee_rot_final, expected_rot, tol=3e-2)


@pytest.mark.parametrize(
    "action_type,cfg_type",
    [
        (TaskSpacePositionAction, TaskSpacePositionActionCfg),
        (TaskSpacePoseAction, TaskSpacePoseActionCfg),
    ],
)
def test_relative_action_latches_pose_once_per_command(panda_action_env, monkeypatch, action_type, cfg_type):
    action = action_type(
        cfg_type(
            asset_name="robot",
            chain_name="arm",
            scale=0.5,
            use_relative_targets=True,
            method=DifferentialIKMethodCfg(),
        ),
        panda_action_env,
    )
    initial_rotation = agx_math.quat_from_angle_axis(agx.Vec3(0.2, 0, 0))
    current = {"rotation": initial_rotation, "position": agx.Vec3(0.4, 0.1, 0.3)}
    targets = []

    def fk(q):
        return current["rotation"], current["position"]

    def ik(*, q_current, target):
        targets.append(target)
        return list(q_current)

    monkeypatch.setattr(action._chain, "compute_FK_b", fk)
    monkeypatch.setattr(action._ik_method, "compute_joint_targets", ik)
    command = [0.2, 0, 0] + ([0, 0, 0.2] if action.action_dim == 6 else [])
    action.process_actions(torch.tensor(command))
    expected_rotation = (
        agx_math.quat_from_angle_axis(agx.Vec3(0, 0, 0.1)) * initial_rotation
        if action.action_dim == 6
        else agx.Quat(*initial_rotation)
    )
    # Mutate the original FK objects as well as changing the measured pose:
    # the cached target must own copies rather than aliasing current state.
    initial_rotation.set(0, 0, 0, 1)
    # The solver is mocked: check target latching on the first and repeated calls
    # here; numerical solver variants are covered in test_ik_methods.py.
    for step in range(10):
        current["position"] = agx.Vec3(0.41 + 0.01 * step, 0.1, 0.3)
        current["rotation"] = agx_math.quat_from_angle_axis(agx.Vec3(0, 0.3, 0))
        action.apply_actions()
        assert tuple(targets[-1][1]) == pytest.approx([0.5, 0.1, 0.3])
        assert _quat_is_close(targets[-1][0], expected_rotation, 1e-7)
    assert action.action_was_accepted == ActionAcceptance.ACCEPTED
    latest_position = tuple(current["position"])
    latest_rotation = agx.Quat(*current["rotation"])
    action.process_actions(torch.tensor(command))
    action.apply_actions()
    assert tuple(targets[-1][1]) == pytest.approx([latest_position[0] + 0.1, latest_position[1], latest_position[2]])
    expected_rotation = (
        agx_math.quat_from_angle_axis(agx.Vec3(0, 0, 0.1)) * latest_rotation
        if action.action_dim == 6
        else latest_rotation
    )
    assert _quat_is_close(targets[-1][0], expected_rotation, 1e-7)
    action.process_actions(torch.zeros(action.action_dim))
    action.apply_actions()
    assert tuple(targets[-1][1]) == pytest.approx(latest_position)
    assert _quat_is_close(targets[-1][0], latest_rotation, 1e-7)


@pytest.mark.parametrize(
    "action_type,cfg_type",
    [
        (TaskSpacePositionAction, TaskSpacePositionActionCfg),
        (TaskSpacePoseAction, TaskSpacePoseActionCfg),
    ],
)
@pytest.mark.parametrize("use_relative_targets", [False, True])
def test_task_space_action_initializes_and_resets_target_to_current_pose(
    panda_action_env, monkeypatch, action_type, cfg_type, use_relative_targets
):
    action = action_type(
        cfg_type(asset_name="robot", chain_name="arm", use_relative_targets=use_relative_targets), panda_action_env
    )
    targets = []
    solves = []

    def ik(*, q_current, target):
        solves.append(target)
        return None

    monkeypatch.setattr(action._ik_method, "compute_joint_targets", ik)
    monkeypatch.setattr(action._asset, "set_joint_position_target", targets.append)
    initial_rotation, initial_position = action._chain.compute_FK_b(q=action._get_current_q())
    assert action.action_was_accepted == ActionAcceptance.NOT_EVALUATED
    action.apply_actions()
    assert len(solves) == 1
    assert tuple(solves[0][1]) == pytest.approx(tuple(initial_position))
    assert _quat_is_close(solves[0][0], initial_rotation, 1e-7)
    action.process_actions(torch.full((action.action_dim,), 0.1))
    action.apply_actions()
    action.apply_actions()
    assert action.action_was_accepted == ActionAcceptance.REJECTED
    assert tuple(solves[1][1]) == pytest.approx(tuple(solves[2][1]))
    reset_rotation = agx_math.quat_from_angle_axis(agx.Vec3(0, 0.3, 0))
    reset_position = agx.Vec3(0.3, 0.2, 0.1)
    monkeypatch.setattr(action._chain, "compute_FK_b", lambda q: (reset_rotation, reset_position))
    assert torch.all(action.raw_actions != 0)
    assert torch.all(action.processed_actions != 0)
    action.reset()
    assert action.action_was_accepted == ActionAcceptance.NOT_EVALUATED
    assert action.raw_actions.tolist() == [0.0] * action.action_dim
    assert action.processed_actions.tolist() == [0.0] * action.action_dim
    action.apply_actions()
    assert len(solves) == 4
    assert tuple(solves[-1][1]) == pytest.approx(tuple(reset_position))
    assert _quat_is_close(solves[-1][0], reset_rotation, 1e-7)
    assert action.action_was_accepted == ActionAcceptance.REJECTED
    expected = {
        name: joint.affine.map_position(value)
        for (name, joint), value in zip(action._joints.items(), action._get_current_q(), strict=True)
    }
    assert targets[-1] == pytest.approx(expected)


@pytest.mark.parametrize(
    "action_type,cfg_type",
    [
        (TaskSpacePositionAction, TaskSpacePositionActionCfg),
        (TaskSpacePoseAction, TaskSpacePoseActionCfg),
    ],
)
def test_absolute_action_uses_fixed_command_with_fresh_joint_state(
    panda_action_env, monkeypatch, action_type, cfg_type
):
    action = action_type(
        cfg_type(asset_name="robot", chain_name="arm", scale=0.5, use_relative_targets=False), panda_action_env
    )
    rotation = agx_math.quat_from_angle_axis(agx.Vec3(0.2, 0, 0))
    current_q = action._get_current_q()
    targets = []
    seeds = []

    def fk(q):
        return rotation, agx.Vec3(0.4, 0.1, 0.3)

    def ik(*, q_current, target):
        seeds.append(list(q_current))
        targets.append(target)
        return list(q_current)

    monkeypatch.setattr(action._chain, "compute_FK_b", fk)
    monkeypatch.setattr(action, "_get_current_q", lambda: list(current_q))
    monkeypatch.setattr(action._ik_method, "compute_joint_targets", ik)
    command = [0.2, 0.4, 0.6] + ([0, 0, 0.2] if action.action_dim == 6 else [])
    expected_rotation = (
        agx_math.quat_from_angle_axis(agx.Vec3(0, 0, 0.1)) if action.action_dim == 6 else agx.Quat(*rotation)
    )
    action.process_actions(torch.tensor(command))
    action.apply_actions()
    rotation = agx.Quat()
    current_q = [q + 0.01 for q in current_q]
    action.apply_actions()

    assert seeds[1] == pytest.approx(current_q)
    assert seeds[1] != seeds[0]
    for _, target_position in targets:
        assert tuple(target_position) == pytest.approx([0.1, 0.2, 0.3])
    assert _quat_is_close(targets[0][0], expected_rotation, 1e-7)
    assert _quat_is_close(targets[1][0], expected_rotation, 1e-7)

    action.process_actions(torch.tensor(command))
    action.apply_actions()
    if action.action_dim == 3:
        assert _quat_is_close(targets[-1][0], rotation, 1e-7)


@pytest.mark.parametrize(
    "action_type,cfg_type,command,expected",
    [
        (TaskSpaceLinearVelocityAction, TaskSpaceLinearVelocityActionCfg, [0.2, 0.4, 0.6], [0.1, 0.2, 0.3, 0, 0, 0]),
        (TaskSpaceTwistAction, TaskSpaceTwistActionCfg, [0.2] * 6, [0.1] * 6),
    ],
)
def test_velocity_target_lifecycle(panda_action_env, monkeypatch, action_type, cfg_type, command, expected):
    action = action_type(cfg_type(asset_name="robot", chain_name="arm", scale=0.5), panda_action_env)
    targets = []

    def ik(*, q_current, target):
        targets.append([*target[0], *target[1]])
        return [0.0] * len(q_current)

    monkeypatch.setattr(
        action._ik_method,
        "compute_joint_targets",
        ik,
    )
    action.apply_actions()
    assert targets[-1] == pytest.approx([0.0] * len(expected))
    action.process_actions(torch.tensor(command))
    action.apply_actions()
    action.apply_actions()
    assert targets[-2] == pytest.approx(expected)
    assert targets[-1] == pytest.approx(expected)
    action.process_actions(torch.tensor(command) * 2)
    action.apply_actions()
    assert targets[-1] == pytest.approx([2 * value for value in expected])
    assert torch.all(action.raw_actions != 0)
    assert torch.all(action.processed_actions != 0)
    action.reset()
    assert action.action_was_accepted == ActionAcceptance.NOT_EVALUATED
    assert action.raw_actions.tolist() == [0.0] * action.action_dim
    assert action.processed_actions.tolist() == [0.0] * action.action_dim
    action.apply_actions()
    assert targets[-1] == pytest.approx([0.0] * len(expected))


@pytest.mark.parametrize(
    ("cfg_type", "method_type"),
    [
        (TaskSpacePositionActionCfg, DifferentialIKMethodCfg),
        (TaskSpacePoseActionCfg, DifferentialIKMethodCfg),
        (TaskSpaceLinearVelocityActionCfg, DifferentialIKMethodCfg),
        (TaskSpaceTwistActionCfg, DifferentialIKMethodCfg),
        (BoomTipPositionActionCfg, BoomTipIKMethodCfg),
        (BoomTipVelocityActionCfg, BoomTipIKMethodCfg),
    ],
)
def test_task_space_action_defaults_match_the_control_objective(cfg_type, method_type):
    cfg = cfg_type(asset_name="robot", chain_name="arm")
    settings = cfg.method
    assert isinstance(settings, method_type)
    assert isinstance(settings, DifferentialIKMethodCfg)
    assert settings.solver == "damped_least_squares"


@pytest.mark.parametrize("cfg_type", [TaskSpacePositionActionCfg, TaskSpaceLinearVelocityActionCfg])
@pytest.mark.parametrize("method", [BoomTipIKMethodCfg(), BoomTipIKMethodCfg(damping_coefficient=0.2)])
def test_orientation_optional_actions_reject_boom_tip_methods(cfg_type, method):
    with pytest.raises(ValueError, match="does not support IK objective"):
        cfg_type(asset_name="robot", chain_name="arm", method=method)


def test_unconstrained_position_action_rejects_full_pose_solver():
    with pytest.raises(ValueError, match="does not support IK objective"):
        TaskSpacePositionActionCfg(
            asset_name="robot", chain_name="arm", constrain_orientation=False, method=PositionIKMethodCfg()
        )


@pytest.mark.parametrize("solver", ["pseudoinverse", "damped_least_squares"])
@pytest.mark.parametrize("constrain_orientation", [False, True])
@pytest.mark.parametrize("velocity", [False, True])
def test_orientation_flag_selects_fixed_objective_with_coupled_jacobian(
    panda_action_env, monkeypatch, solver, constrain_orientation, velocity
):
    cfg_type = TaskSpaceLinearVelocityActionCfg if velocity else TaskSpacePositionActionCfg
    cfg = cfg_type(
        asset_name="robot",
        chain_name="arm",
        scale=1.0,
        method=DifferentialIKMethodCfg(solver=solver, damping_coefficient=0.3),
    )
    # Overrides made after config construction must also select the right method.
    cfg.constrain_orientation = constrain_orientation
    action = cast(
        TaskSpacePositionAction | TaskSpaceLinearVelocityAction,
        cast(Any, cfg.class_type)(cfg, panda_action_env),
    )
    q = [0.0] * action._num_joints
    monkeypatch.setattr(action, "_get_current_q", lambda: q)
    rotation = agx_math.quat_from_angle_axis(agx.Vec3(0.2, -0.1, 0.3))
    monkeypatch.setattr(action._chain, "compute_FK_b", lambda q: (rotation, agx.Vec3()))
    jacobian = np.zeros((6, len(q)))
    jacobian[:3, :3] = 2.0 * np.eye(3)
    jacobian[3:, :3] = 3.0 * np.eye(3)
    monkeypatch.setattr(action._chain, "compute_jacobian", lambda q_current: jacobian)
    emitted = []
    setter = "set_joint_velocity_target" if velocity else "set_joint_position_target"
    monkeypatch.setattr(action._asset, setter, emitted.append)
    command = [0.1, -0.2, 0.3]
    action.process_actions(torch.tensor(command))
    action.apply_actions()
    damping_squared = 0.3**2 if solver == "damped_least_squares" else 0.0
    denominator = 4.0 + (9.0 if constrain_orientation else 0.0) + damping_squared
    expected = [2.0 * value / denominator for value in command] + [0.0] * (len(q) - 3)
    joint_values = [
        action._joints[name].affine.map_velocity(value) if velocity else action._joints[name].affine.map_position(value)
        for name, value in zip(action.joint_names, expected, strict=True)
    ]
    assert emitted[-1] == pytest.approx(dict(zip(action.joint_names, joint_values, strict=True)))
    assert action.action_was_accepted == ActionAcceptance.ACCEPTED


@pytest.mark.parametrize("relative", [False, True])
def test_unconstrained_position_target_lifecycle(panda_action_env, monkeypatch, relative):
    action = TaskSpacePositionAction(
        TaskSpacePositionActionCfg(
            asset_name="robot", chain_name="arm", constrain_orientation=False, use_relative_targets=relative
        ),
        panda_action_env,
    )
    assert isinstance(action._target[1], agx.Vec3)
    position = agx.Vec3(0.5, -0.1, 0.2)
    monkeypatch.setattr(action._chain, "compute_FK_b", lambda q: (agx.Quat(), position))
    action.process_actions(torch.tensor([0.1, 0.2, 0.3]))
    expected = [0.6, 0.1, 0.5] if relative else [0.1, 0.2, 0.3]
    assert isinstance(action._target[1], agx.Vec3)
    assert list(action._target[1]) == pytest.approx(expected)
    position = agx.Vec3(0.8, 0.4, 0.3)
    assert list(action._target[1]) == pytest.approx(expected)
    action.reset()
    assert isinstance(action._target[1], agx.Vec3)
    assert list(action._target[1]) == pytest.approx(list(position))


@pytest.mark.parametrize("constrain_orientation", [False, True])
def test_linear_velocity_orientation_flag_target_lifecycle(panda_action_env, constrain_orientation):
    action = TaskSpaceLinearVelocityAction(
        TaskSpaceLinearVelocityActionCfg(
            asset_name="robot", chain_name="arm", constrain_orientation=constrain_orientation
        ),
        panda_action_env,
    )
    for command in ([0.0] * 3, [0.1, -0.2, 0.3]):
        action.process_actions(torch.tensor(command))
        assert isinstance(action._target[0], agx.Vec3)
        assert list(action._target[0]) == pytest.approx(command)
    action.reset()
    values = list(action._target[0])
    assert values == pytest.approx([0.0] * len(values))


@pytest.mark.parametrize(
    "cfg_type",
    [TaskSpacePositionActionCfg, TaskSpacePoseActionCfg, TaskSpaceLinearVelocityActionCfg, TaskSpaceTwistActionCfg],
)
def test_task_space_action_constructs_configured_method_class(panda_action_env, cfg_type):
    from agxcave.agxenvs.mdp.actions.ik_methods import DifferentialIKMethod

    class CustomDifferentialIKMethod(DifferentialIKMethod):
        pass

    method_cfg = DifferentialIKMethodCfg(class_type=CustomDifferentialIKMethod, damping_coefficient=0.2)
    cfg = cfg_type(asset_name="robot", chain_name="arm", method=method_cfg)
    action = cfg.class_type(cfg, panda_action_env)
    assert isinstance(action._ik_method, CustomDifferentialIKMethod)
    assert action._ik_method.cfg is cfg.method
    assert action._ik_method.cfg.damping_coefficient == 0.2

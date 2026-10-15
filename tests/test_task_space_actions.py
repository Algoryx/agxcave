import math
from collections.abc import Generator
from dataclasses import dataclass, replace
from typing import Any, cast

import agx
import pytest
import torch

pytest.importorskip("agx", reason="AGX Dynamics bindings are required for task-space action tests.")

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.assets.articulation_cfg import ArticulationCfg
from agxcave.agxenvs.assets.asset_cfg import AssetBaseCfg
from agxcave.agxenvs.assets.Franka.franka import FRANKA_PANDA_CFG
from agxcave.agxenvs.assets.GoFa.gofa import GOFA_5_SCHUNK_EGPC_FINGER2_VEL_CTRL_CFG
from agxcave.agxenvs.assets.kinematic_chain_cfg import KinematicChainCfg
from agxcave.agxenvs.common import ViewerCfg
from agxcave.agxenvs.managers.action_manager import ActionAcceptance
from agxcave.agxenvs.mdp.actions.actions_cfg import (
    CylindricalTaskSpaceActionCfg,
    BoomTipPositionActionCfg,
    BoomTipVelocityActionCfg,
    PositionDifferentialIKMethodCfg,
    PositionIKMethodCfg,
    TaskSpaceLinearVelocityActionCfg,
    TaskSpacePoseActionCfg,
    TaskSpacePositionActionCfg,
    TaskSpaceTwistActionCfg,
    VelocityDifferentialIKMethodCfg,
)
from agxcave.agxenvs.mdp.actions.boom_tip_actions import (
    BoomTipPositionAction,
    BoomTipVelocityAction,
)
from agxcave.agxenvs.mdp.actions.task_space_actions import (
    CylindricalTaskSpaceAction,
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
        (TaskSpacePoseActionCfg, PositionDifferentialIKMethodCfg(task_space_components=("linear",))),
        (TaskSpaceTwistActionCfg, VelocityDifferentialIKMethodCfg(task_space_components=("linear",))),
    ],
)
def test_task_space_actions_reject_differential_ik_that_omits_commanded_rotation(cfg_type, method):
    with pytest.raises(ValueError, match="task_space_components"):
        cfg_type(asset_name="robot", chain_name="arm", method=method)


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
def panda_action_env(sim_ctx) -> Generator[ManagerBasedEnv, None, None]:
    scene = InteractiveScene(cfg=_SceneCfg(), sim_ctx=sim_ctx)
    scene.reset()
    try:
        yield cast(ManagerBasedEnv, _Env(scene=scene))
    finally:
        scene.close()


@pytest.fixture()
def multi_chain_panda_action_env(sim_ctx) -> Generator[ManagerBasedEnv, None, None]:
    scene = InteractiveScene(cfg=_MultiChainSceneCfg(), sim_ctx=sim_ctx)
    scene.reset()
    try:
        yield cast(ManagerBasedEnv, _Env(scene=scene))
    finally:
        scene.close()


@pytest.fixture()
def panda_action_runtime_env(request) -> Generator[ManagerBasedEnv, None, None]:
    render = request.config.getoption("--view-agx")
    sim_ctx = SimulationContext(
        SimulationCfg(headless=not render, render_interval=1 if render else 0),
        agx_args=None,
    )
    scene = InteractiveScene(cfg=_SceneCfg(), sim_ctx=sim_ctx)
    scene.reset()
    viewer = Viewer(_TEST_VIEWER_CFG) if render else None
    try:
        yield cast(ManagerBasedEnv, _RuntimeEnv(scene=scene, sim_ctx=sim_ctx, render=render, viewer=viewer))
    finally:
        if viewer is not None:
            viewer.close()
        scene.close()
        sim_ctx.close()


@pytest.fixture()
def gofa_velocity_action_runtime_env(request) -> Generator[ManagerBasedEnv, None, None]:
    render = request.config.getoption("--view-agx")
    sim_ctx = SimulationContext(
        SimulationCfg(headless=not render, render_interval=1 if render else 0),
        agx_args=None,
    )
    scene = InteractiveScene(cfg=_GoFaVelocitySceneCfg(), sim_ctx=sim_ctx)
    scene.reset()
    viewer = Viewer(_TEST_VIEWER_CFG) if render else None
    try:
        yield cast(ManagerBasedEnv, _RuntimeEnv(scene=scene, sim_ctx=sim_ctx, render=render, viewer=viewer))
    finally:
        if viewer is not None:
            viewer.close()
        scene.close()
        sim_ctx.close()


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

    robot = cast(ArticulationCfg, multi_chain_panda_action_env.scene.assets["robot"])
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


@pytest.mark.parametrize(
    ("use_relative_targets", "command", "current_position", "origin_position", "expected_position"),
    [
        (False, [2.0, 0.5 * math.pi, 0.3], agx.Vec3(0.4, 0.1, 0.2), agx.Vec3(0.5, 0.0, 0.0), [0.5, 2.0, 0.3]),
        (True, [0.5, 0.5 * math.pi, 0.1], agx.Vec3(1.0, 0.0, 0.2), agx.Vec3(), [0.0, 1.5, 0.3]),
    ],
)
def test_cylindrical_task_space_action_converts_target_to_cartesian(
    panda_action_env: ManagerBasedEnv,
    monkeypatch: pytest.MonkeyPatch,
    use_relative_targets: bool,
    command: list[float],
    current_position: agx.Vec3,
    origin_position: agx.Vec3,
    expected_position: list[float],
):
    action = CylindricalTaskSpaceAction(
        CylindricalTaskSpaceActionCfg(
            asset_name="robot",
            chain_name="arm",
            cylindrical_origin_joint_name="panda_joint1",
            scale=1.0,
            use_relative_targets=use_relative_targets,
            method=PositionDifferentialIKMethodCfg(task_space_components=("linear",)),
        ),
        panda_action_env,
    )
    rotation = agx_math.quat_from_angle_axis(agx.Vec3(0.1, 0.2, 0.3))
    monkeypatch.setattr(action._chain, "compute_FK_b", lambda q: (rotation, current_position))
    monkeypatch.setattr(action, "_cylindrical_origin_b", lambda: origin_position)
    monkeypatch.setattr(action, "_cylindrical_vector_to_b", lambda vector: vector)
    monkeypatch.setattr(action, "_vector_b_to_cylindrical", lambda vector: vector)

    action.process_actions(torch.tensor(command, device=action.device))

    target_rotation, target_position = action._target
    assert _quat_is_close(target_rotation, rotation, 1e-7)
    assert tuple(target_position) == pytest.approx(expected_position, abs=1e-7)


@pytest.mark.parametrize("attachment", ["body0", "body1", "world"])
def test_cylindrical_reference_includes_attachment_body_transform(panda_action_env, monkeypatch, attachment):
    index = 0 if attachment == "body0" else 1
    action = CylindricalTaskSpaceAction(
        CylindricalTaskSpaceActionCfg(
            asset_name="robot",
            chain_name="arm",
            cylindrical_origin_joint_name="panda_joint1",
            cylindrical_origin_attachment_index=index,
        ),
        panda_action_env,
    )
    base = action._asset.get_rigid_body(action._chain.cfg.base_body)
    base.setPosition(agx.Vec3(7.0, -3.0, 2.0))
    base.setRotation(agx.Quat(0.4, agx.Vec3.Y_AXIS()))
    bodies = [agx.RigidBody(), agx.RigidBody() if attachment != "world" else None]
    bodies[0].setPosition(agx.Vec3(1.0, 2.0, 3.0))
    bodies[0].setRotation(agx.Quat(0.7, agx.Vec3.X_AXIS()))
    if bodies[1] is not None:
        bodies[1].setPosition(agx.Vec3(-2.0, 4.0, 1.0))
        bodies[1].setRotation(agx.Quat(-0.5, agx.Vec3.Y_AXIS()))
    expected_world = agx.Frame(agx.AffineMatrix4x4(agx.Quat(0.3, agx.Vec3.Z_AXIS()), agx.Vec3(3.0, 1.0, 5.0)))
    frames = [
        agx.Frame(expected_world.getMatrix() * body.getFrame().getMatrix().inverse())
        if body is not None
        else agx.Frame(expected_world.getMatrix())
        for body in bodies
    ]
    hinge = agx.Hinge(bodies[0], frames[0], bodies[1], frames[1])
    monkeypatch.setattr(action, "_cylindrical_origin_constraint", hinge)
    vector = agx.Vec3(0.2, -0.4, 0.7)
    for displacement in (agx.Vec3(), agx.Vec3(0.5, -1.0, 2.0)):
        if bodies[index] is not None:
            bodies[index].setPosition(bodies[index].getPosition() + displacement)
            expected_world.setTranslate(expected_world.getTranslate() + displacement)
        expected_origin = base.getFrame().transformPointToLocal(expected_world.getTranslate())
        expected_vector = base.getFrame().transformVectorToLocal(expected_world.transformVectorToWorld(vector))
        assert tuple(action._cylindrical_origin_b()) == pytest.approx(tuple(expected_origin))
        assert tuple(action._cylindrical_vector_to_b(vector)) == pytest.approx(tuple(expected_vector))
        assert tuple(action._vector_b_to_cylindrical(expected_vector)) == pytest.approx(tuple(vector))


@pytest.mark.parametrize("cfg_type", [BoomTipVelocityActionCfg, BoomTipPositionActionCfg])
def test_boom_tip_action_initializes_target_once_with_resolved_theta_joint(panda_action_env, monkeypatch, cfg_type):
    action_type = cfg_type.class_type
    initial_target = action_type.initial_target.fget
    targets = []

    def capture_initial_target(action):
        target = initial_target(action)
        targets.append(target)
        return target

    monkeypatch.setattr(action_type, "initial_target", property(capture_initial_target))
    action = action_type(
        cfg_type(
            asset_name="robot",
            chain_name="arm",
            cylindrical_origin_joint_name="panda_joint1",
            theta_joint_name="panda_joint3",
        ),
        panda_action_env,
    )
    theta_index = action.joint_names.index("panda_joint3")
    expected_theta = 0.0 if cfg_type is BoomTipVelocityActionCfg else action._get_current_q()[theta_index]
    assert theta_index != 0
    assert len(targets) == 1
    assert action._target.fixed_joint_targets == {theta_index: expected_theta}
    action.reset()
    assert len(targets) == 2
    assert action._target.fixed_joint_targets == {theta_index: expected_theta}


def test_boom_tip_velocity_action_converts_target_to_cartesian_velocity(
    panda_action_env: ManagerBasedEnv,
    monkeypatch: pytest.MonkeyPatch,
):
    action = BoomTipVelocityAction(
        BoomTipVelocityActionCfg(
            asset_name="robot",
            chain_name="arm",
            cylindrical_origin_joint_name="panda_joint1",
            theta_joint_name="panda_joint1",
            scale=1.0,
        ),
        panda_action_env,
    )
    command = [0.5, 1.5, -0.2]
    monkeypatch.setattr(
        action, "_cylindrical_frame_b", lambda: agx.AffineMatrix4x4(agx.Quat(), agx.Vec3(1.0, 0.0, 0.0))
    )
    monkeypatch.setattr(action._chain, "compute_FK_b", lambda q: (agx.Quat(), agx.Vec3(3.0, 0.0, 0.2)))

    action.process_actions(torch.tensor(command, device=action.device))
    action.apply_actions()

    fixed_joint_targets = action._target.fixed_joint_targets
    linear_velocity, angular_velocity = action._target.remaining_task_target
    assert fixed_joint_targets[action._theta_joint_index] == pytest.approx(command[1])
    assert tuple(linear_velocity) == pytest.approx([command[0], 0.0, command[2]])
    assert tuple(angular_velocity) == pytest.approx([0.0, 0.0, 0.0])


def test_boom_tip_velocity_action_follows_tip_pose_on_every_physics_step(
    panda_action_env: ManagerBasedEnv,
    monkeypatch: pytest.MonkeyPatch,
):
    action = BoomTipVelocityAction(
        BoomTipVelocityActionCfg(
            asset_name="robot",
            chain_name="arm",
            cylindrical_origin_joint_name="panda_joint1",
            theta_joint_name="panda_joint1",
            scale=1.0,
        ),
        panda_action_env,
    )
    theta_joint = 0.7
    monkeypatch.setattr(action, "_get_current_q", lambda: [theta_joint] + [0.0] * (action._num_joints - 1))
    monkeypatch.setattr(action, "_cylindrical_frame_b", lambda: agx.AffineMatrix4x4(agx.Quat(), agx.Vec3()))
    # Opposite slew sign and nonzero azimuth offset, matching the forwarder case.
    monkeypatch.setattr(
        action._chain,
        "compute_FK_b",
        lambda q: (agx.Quat(), agx.Vec3(2.0 * math.cos(1.9 - q[0]), 2.0 * math.sin(1.9 - q[0]), 0.3)),
    )
    action.process_actions(torch.tensor([1.0, 0.0, 0.0], device=action.device))
    for theta_joint in (0.7, 1.2, 1.5, 2.2):
        action.apply_actions()
        linear_velocity, _ = action._target.remaining_task_target
        assert tuple(linear_velocity) == pytest.approx([math.cos(1.9 - theta_joint), math.sin(1.9 - theta_joint), 0.0])

    action.reset()
    action.apply_actions()
    assert tuple(action._target.remaining_task_target[0]) == pytest.approx([0.0, 0.0, 0.0])


def test_boom_tip_velocity_action_moves_only_theta_joint_for_pure_theta_command(
    panda_action_env: ManagerBasedEnv, monkeypatch: pytest.MonkeyPatch
):
    action = BoomTipVelocityAction(
        BoomTipVelocityActionCfg(
            asset_name="robot",
            chain_name="arm",
            cylindrical_origin_joint_name="panda_joint1",
            theta_joint_name="panda_joint1",
            scale=1.0,
        ),
        panda_action_env,
    )
    joint_targets: list[dict[str, float]] = []
    monkeypatch.setattr(action, "_cylindrical_frame_b", lambda: agx.AffineMatrix4x4(agx.Quat(), agx.Vec3()))
    # Slew-only control must also work when the radial direction is undefined.
    monkeypatch.setattr(action._chain, "compute_FK_b", lambda q: (agx.Quat(), agx.Vec3()))
    monkeypatch.setattr(action._asset, "set_joint_velocity_target", joint_targets.append)

    command = torch.tensor([0.0, 0.3, 0.0], device=action.device)
    action.process_actions(command)
    action.apply_actions()

    assert action.action_was_accepted == ActionAcceptance.ACCEPTED
    assert joint_targets == [
        {
            name: joint.affine.scale * (command[1].item() if name == "panda_joint1" else 0.0)
            for name, joint in action._joints.items()
        }
    ]


def test_boom_tip_position_action_converts_cylindrical_target_and_directly_targets_theta(
    panda_action_env: ManagerBasedEnv,
    monkeypatch: pytest.MonkeyPatch,
):
    action = BoomTipPositionAction(
        BoomTipPositionActionCfg(
            asset_name="robot",
            chain_name="arm",
            cylindrical_origin_joint_name="panda_joint1",
            theta_joint_name="panda_joint1",
            scale=1.0,
        ),
        panda_action_env,
    )
    rotation = agx_math.quat_from_angle_axis(agx.Vec3(0.1, 0.2, 0.3))
    monkeypatch.setattr(action, "_get_current_q", lambda: [0.0] * action._num_joints)
    monkeypatch.setattr(
        action._chain,
        "compute_FK_b",
        lambda q: (rotation, agx.Vec3(0.5 + 2.0 * math.cos(q[0]), 2.0 * math.sin(q[0]), 0.2)),
    )
    monkeypatch.setattr(
        action, "_cylindrical_frame_b", lambda: agx.AffineMatrix4x4(agx.Quat(), agx.Vec3(0.5, 0.0, 0.0))
    )

    action.process_actions(torch.tensor([2.0, 0.5 * math.pi, 0.3], device=action.device))

    fixed_joint_targets = action._target.fixed_joint_targets
    target_rotation, target_position = action._target.remaining_task_target
    assert fixed_joint_targets[action._theta_joint_index] == pytest.approx(0.5 * math.pi)
    assert _quat_is_close(target_rotation, rotation, 1e-7)
    assert tuple(target_position) == pytest.approx([0.5, 2.0, 0.3])


def test_boom_tip_position_action_uses_fk_slew_sign_and_offset(
    panda_action_env: ManagerBasedEnv,
    monkeypatch: pytest.MonkeyPatch,
):
    action = BoomTipPositionAction(
        BoomTipPositionActionCfg(
            asset_name="robot",
            chain_name="arm",
            cylindrical_origin_joint_name="panda_joint1",
            theta_joint_name="panda_joint1",
            scale=1.0,
        ),
        panda_action_env,
    )
    theta_joint = 0.7
    theta_cylindrical = 1.2
    theta_joint_target = 1.0
    theta_cylindrical_target = theta_cylindrical - (theta_joint_target - theta_joint)
    monkeypatch.setattr(action, "_get_current_q", lambda: [theta_joint] + [0.0] * (action._num_joints - 1))
    monkeypatch.setattr(
        action._chain,
        "compute_FK_b",
        lambda q: (
            agx.Quat(),
            agx.Vec3(
                2.0 * math.cos(theta_cylindrical - (q[0] - theta_joint)),
                2.0 * math.sin(theta_cylindrical - (q[0] - theta_joint)),
                0.3,
            ),
        ),
    )
    monkeypatch.setattr(action, "_cylindrical_frame_b", lambda: agx.AffineMatrix4x4(agx.Quat(), agx.Vec3()))

    action.process_actions(torch.tensor([3.0, theta_joint_target, 0.4], device=action.device))

    fixed_joint_targets = action._target.fixed_joint_targets
    _, target_position = action._target.remaining_task_target
    assert fixed_joint_targets[action._theta_joint_index] == pytest.approx(theta_joint_target)
    assert tuple(target_position) == pytest.approx(
        [
            3.0 * math.cos(theta_cylindrical_target),
            3.0 * math.sin(theta_cylindrical_target),
            0.4,
        ]
    )


def test_relative_boom_tip_position_action_keeps_current_tip_position_for_a_zero_command(
    panda_action_env: ManagerBasedEnv,
    monkeypatch: pytest.MonkeyPatch,
):
    action = BoomTipPositionAction(
        BoomTipPositionActionCfg(
            asset_name="robot",
            chain_name="arm",
            cylindrical_origin_joint_name="panda_joint1",
            theta_joint_name="panda_joint1",
            scale=1.0,
            use_relative_targets=True,
        ),
        panda_action_env,
    )
    current_position = agx.Vec3(2.0 * math.cos(0.7), 2.0 * math.sin(0.7), 0.3)
    monkeypatch.setattr(action, "_get_current_q", lambda: [0.7] + [0.0] * (action._num_joints - 1))
    monkeypatch.setattr(action._chain, "compute_FK_b", lambda q: (agx.Quat(), current_position))
    monkeypatch.setattr(action, "_cylindrical_frame_b", lambda: agx.AffineMatrix4x4(agx.Quat(), agx.Vec3()))
    action.reset()

    action.process_actions(torch.zeros(3, device=action.device))

    fixed_joint_targets = action._target.fixed_joint_targets
    _, target_position = action._target.remaining_task_target
    assert fixed_joint_targets[action._theta_joint_index] == pytest.approx(0.7)
    assert tuple(target_position) == pytest.approx(tuple(current_position))


def test_boom_tip_position_action_sends_controlled_joint_position_targets(
    panda_action_env: ManagerBasedEnv,
    monkeypatch: pytest.MonkeyPatch,
):
    action = BoomTipPositionAction(
        BoomTipPositionActionCfg(
            asset_name="robot",
            chain_name="arm",
            cylindrical_origin_joint_name="panda_joint1",
            theta_joint_name="panda_joint1",
            scale=1.0,
        ),
        panda_action_env,
    )
    candidate = [0.1 * index for index in range(action._num_joints)]
    joint_position_targets: list[dict[str, float]] = []
    monkeypatch.setattr(action, "_get_current_q", lambda: [0.0] * action._num_joints)
    monkeypatch.setattr(action._ik_method, "compute_joint_targets", lambda **_: candidate)
    monkeypatch.setattr(action._asset, "set_joint_position_target", joint_position_targets.append)

    action.apply_actions()

    assert action.action_was_accepted == ActionAcceptance.ACCEPTED
    assert joint_position_targets == [
        {
            name: joint.affine.map(value)
            for name, joint, value in zip(action._joints, action._joints.values(), candidate, strict=True)
        }
    ]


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
        jname: action._joints[jname].affine.map(v) for jname, v in zip(action._joints, q_candidate, strict=True)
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
        jname: action._joints[jname].affine.map(v) for jname, v in zip(action._joints, q_current, strict=True)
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
    differential_ik_cfg = PositionDifferentialIKMethodCfg(solver="damped_least_squares", damping_coefficient=0.02)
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

    def _fake_compute_joint_targets(*, q_current, target):
        captured["q_current"] = list(q_current)
        captured["target"] = target
        return None

    def _fake_set_joint_position_target(target):
        captured["joint_target"] = target

    monkeypatch.setattr(action._chain, "compute_FK_b", _fake_fk_b)
    monkeypatch.setattr(action._ik_method, "compute_joint_targets", _fake_compute_joint_targets)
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
        jname: action._joints[jname].affine.map(v) for jname, v in zip(action._joints, q_current, strict=True)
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
        jname: action._joints[jname].affine.map(v) for jname, v in zip(action._joints, q_candidate, strict=True)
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
    differential_ik_cfg = PositionDifferentialIKMethodCfg(solver="damped_least_squares", damping_coefficient=0.02)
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

    def _fake_compute_joint_targets(*, q_current, target):
        captured["q_current"] = list(q_current)
        captured["target"] = target
        return q_candidate

    def _fake_set_joint_position_target(target):
        captured["joint_target"] = target

    monkeypatch.setattr(action._chain, "compute_FK_b", _fake_fk_b)
    monkeypatch.setattr(action._ik_method, "compute_joint_targets", _fake_compute_joint_targets)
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
        jname: action._joints[jname].affine.map(v) for jname, v in zip(action._joints, q_candidate, strict=True)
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

    def _fake_compute_joint_targets(*, q_current, target):
        captured["q_current"] = list(q_current)
        captured["target"] = target
        return q_candidate

    def _fake_set_joint_velocity_target(target):
        captured["joint_target"] = target

    monkeypatch.setattr(action._ik_method, "compute_joint_targets", _fake_compute_joint_targets)
    monkeypatch.setattr(action._asset, "set_joint_velocity_target", _fake_set_joint_velocity_target)

    action.process_actions(torch.tensor(command, device=action.device))
    action.apply_actions()

    assert action.action_was_accepted == ActionAcceptance.ACCEPTED
    assert captured["q_current"] == pytest.approx(q_current)
    linear_velocity, angular_velocity = cast(Any, captured["target"])
    assert [*linear_velocity, *angular_velocity] == pytest.approx(expected_twist)
    assert captured["joint_target"] == {
        jname: action._joints[jname].affine.scale * value
        for jname, value in zip(action._joints, q_candidate, strict=True)
    }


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

    def _fake_compute_joint_targets(*, q_current, target):
        captured["q_current"] = list(q_current)
        captured["target"] = target
        return None

    def _fake_set_joint_velocity_target(target):
        captured["joint_target"] = target

    monkeypatch.setattr(action._ik_method, "compute_joint_targets", _fake_compute_joint_targets)
    monkeypatch.setattr(action._asset, "set_joint_velocity_target", _fake_set_joint_velocity_target)

    action.process_actions(torch.tensor(command, device=action.device))
    action.apply_actions()

    assert action.action_was_accepted == ActionAcceptance.REJECTED
    assert captured["joint_target"] == {jname: 0.0 for jname in action.joint_names}


@pytest.mark.parametrize(
    "cfg",
    [
        TaskSpaceLinearVelocityActionCfg(asset_name="robot", chain_name="arm"),
        TaskSpaceTwistActionCfg(asset_name="robot", chain_name="arm"),
        BoomTipVelocityActionCfg(
            asset_name="robot",
            chain_name="arm",
            cylindrical_origin_joint_name="panda_joint1",
            theta_joint_name="panda_joint1",
        ),
    ],
    ids=["linear", "twist", "boom_tip"],
)
@pytest.mark.parametrize("velocity", [0.3, 0.0, None], ids=["moving", "stopped", "ik_failure"])
def test_velocity_actions_ignore_affine_position_offsets(panda_action_env, monkeypatch, cfg, velocity):
    action = cfg.class_type(cfg, panda_action_env)
    targets = []
    for index, joint in enumerate(action._joints.values()):
        monkeypatch.setattr(joint.affine, "scale", 2.0 if index % 2 == 0 else -3.0)
        monkeypatch.setattr(joint.affine, "offset", 5.0 + index)
    candidate = None if velocity is None else [velocity] * action._num_joints
    monkeypatch.setattr(action._ik_method, "compute_joint_targets", lambda **_: candidate)
    monkeypatch.setattr(action._asset, "set_joint_velocity_target", targets.append)

    action.process_actions(torch.zeros(action.action_dim, device=action.device))
    action.apply_actions()

    expected_velocity = 0.0 if velocity is None else velocity
    assert targets == [
        {name: (2.0 if index % 2 == 0 else -3.0) * expected_velocity for index, name in enumerate(action.joint_names)}
    ]


def test_task_space_pose_action_reaches_relative_target_in_sim(panda_action_runtime_env: ManagerBasedEnv):
    runtime_env = cast(_RuntimeEnv, panda_action_runtime_env)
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
        runtime_env.sim_ctx.step(render=runtime_env.render)  # type: ignore[union-attr]

    q_final = action._get_current_q()
    ee_rot_final, ee_pos_final = action._chain.compute_FK_b(q=q_final)

    assert tuple(cast(Any, ee_pos_final)) == pytest.approx(tuple(cast(Any, expected_pos)), abs=2e-2)
    assert _quat_is_close(ee_rot_final, expected_rot, tol=2e-2)


def test_task_space_twist_action_follows_twist_in_sim(gofa_velocity_action_runtime_env: ManagerBasedEnv):
    runtime_env = cast(_RuntimeEnv, gofa_velocity_action_runtime_env)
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
        runtime_env.sim_ctx.step(render=runtime_env.render)  # type: ignore[union-attr]

    q_final = action._get_current_q()
    ee_rot_final, ee_pos_final = action._chain.compute_FK_b(q=q_final)
    duration = 180 * runtime_env.sim_ctx.dt  # type: ignore[union-attr]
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
@pytest.mark.parametrize("decimation", [1, 4, 10])
@pytest.mark.parametrize("method", [PositionIKMethodCfg(), PositionDifferentialIKMethodCfg()])
def test_relative_action_latches_pose_once_per_command(
    panda_action_env, monkeypatch, action_type, cfg_type, decimation, method
):
    action = action_type(
        cfg_type(asset_name="robot", chain_name="arm", scale=0.5, use_relative_targets=True, method=method),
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
    for step in range(decimation):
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
    action.reset()
    assert action.action_was_accepted == ActionAcceptance.NOT_EVALUATED
    action.apply_actions()
    assert len(solves) == 4
    assert tuple(solves[-1][1]) == pytest.approx(tuple(reset_position))
    assert _quat_is_close(solves[-1][0], reset_rotation, 1e-7)
    assert action.action_was_accepted == ActionAcceptance.REJECTED
    expected = {
        name: joint.affine.map(value)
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

    monkeypatch.setattr(action._ik_method, "compute_joint_targets", ik)
    action.apply_actions()
    assert targets[-1] == pytest.approx([0.0] * 6)
    action.process_actions(torch.tensor(command))
    action.apply_actions()
    action.apply_actions()
    assert targets[-2] == pytest.approx(expected)
    assert targets[-1] == pytest.approx(expected)
    action.process_actions(torch.tensor(command) * 2)
    action.apply_actions()
    assert targets[-1] == pytest.approx([2 * value for value in expected])
    action.reset()
    assert action.action_was_accepted == ActionAcceptance.NOT_EVALUATED
    action.apply_actions()
    assert targets[-1] == pytest.approx([0.0] * 6)

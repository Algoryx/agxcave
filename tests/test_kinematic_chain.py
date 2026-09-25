import math
from collections.abc import Generator
from dataclasses import replace
from typing import Literal, Sequence

import pytest

pytest.importorskip("agx", reason="AGX Dynamics bindings are required for kinematic chain tests.")

from agxcave.agxenvs.assets.articulation import Articulation
from agxcave.agxenvs.assets.asset_cfg import AssetBaseCfg
from agxcave.agxenvs.assets.Franka.franka import FRANKA_PANDA_CFG
from agxcave.agxenvs.assets.kinematic_chain import KinematicChain
from agxcave.agxenvs.assets.kinematic_chain_cfg import KinematicChainCfg
from agxcave.agxenvs.scene import InteractiveScene, InteractiveSceneCfg
from agxcave.agxenvs.utils.configclass import configclass


@configclass
class _SceneCfg(InteractiveSceneCfg):
    # A chain must use its own observer frame rather than the articulation-wide
    # frame. The production Panda config retains the latter for non-chain users.
    robot: AssetBaseCfg = replace(FRANKA_PANDA_CFG, ee_frame_name=None)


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


@pytest.fixture()
def panda_scene(sim_ctx) -> Generator[InteractiveScene, None, None]:
    scene = InteractiveScene(cfg=_SceneCfg(), sim_ctx=sim_ctx)
    scene.reset()
    try:
        yield scene
    finally:
        scene.close()


@pytest.fixture()
def multi_chain_panda_scene(sim_ctx) -> Generator[InteractiveScene, None, None]:
    scene = InteractiveScene(cfg=_MultiChainSceneCfg(), sim_ctx=sim_ctx)
    scene.reset()
    try:
        yield scene
    finally:
        scene.close()


def _current_chain_q(robot, chain_name: str = "arm") -> list[float]:
    joint_names = tuple(
        joint.getName().removeprefix(f"{robot.model_name}.")
        for joint in robot.kinematic_chains[chain_name].controllable_joints
    )
    return [
        robot.joint_interface.joints[name].affine.inv_map(robot.joint_interface.joints[name].position)
        for name in joint_names
    ]


def _assert_vec_close(actual: Sequence[float], expected: Sequence[float], tol: float) -> None:
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected, strict=True):
        assert math.isclose(a, e, abs_tol=tol)


def _assert_quat_close(actual: Sequence[float], expected: Sequence[float], tol: float) -> None:
    _assert_vec_close(actual, expected, tol)


def test_kinematic_chain_controllable_joint_count_matches_agx_chain(panda_scene):
    robot = panda_scene.assets["robot"]
    chain = robot.kinematic_chains["arm"]

    assert len(chain.controllable_joints) == chain.agx_chain.getNumJoints()


def test_articulation_kinematic_chains_exposes_explicitly_named_chain(panda_scene):
    robot = panda_scene.assets["robot"]

    assert isinstance(robot.kinematic_chains["arm"], KinematicChain)


def test_articulation_kinematic_chains_exposes_named_chains(multi_chain_panda_scene):
    robot = multi_chain_panda_scene.assets["robot"]

    primary = robot.kinematic_chains["primary"]
    secondary = robot.kinematic_chains["secondary"]

    assert isinstance(primary, KinematicChain)
    assert isinstance(secondary, KinematicChain)
    assert primary is not secondary


def test_articulation_kinematic_chains_raises_for_missing_name():
    robot = object.__new__(Articulation)
    robot._kinematic_chains = {}

    with pytest.raises(KeyError, match="left_arm"):
        _ = robot.kinematic_chains["left_arm"]


def test_kinematic_chain_fk_world_matches_panda_ee_frame(panda_scene):
    robot = panda_scene.assets["robot"]
    chain = robot.kinematic_chains["arm"]

    q_current = _current_chain_q(robot)
    rot_w_fk, pos_w_fk = chain.compute_FK_w(q_current)
    assert chain.cfg.ee_frame_name is not None
    ee_frame = robot.get_observer_frame(chain.cfg.ee_frame_name)
    rot_w_actual = tuple(ee_frame.getRotation())
    pos_w_actual = tuple(ee_frame.getPosition())

    _assert_quat_close(tuple(rot_w_fk), rot_w_actual, tol=5e-3)
    _assert_vec_close(tuple(pos_w_fk), pos_w_actual, tol=5e-3)


def test_kinematic_chain_ik_round_trip_from_current_fk_pose(panda_scene):
    robot = panda_scene.assets["robot"]
    chain = robot.kinematic_chains["arm"]

    q_current = _current_chain_q(robot)
    current_pose = chain.compute_FK_b(q_current)
    q_solved = chain.compute_joint_position_targets_ik_b(q_current=q_current, target_pose=current_pose)

    assert q_solved is not None
    assert len(q_solved) == len(q_current)
    _assert_vec_close(q_solved, q_current, tol=5e-2)


@pytest.mark.parametrize("solver", ["pseudoinverse", "damped_least_squares"])
def test_kinematic_chain_differential_ik_round_trip_from_current_fk_pose(
    panda_scene,
    solver: Literal["pseudoinverse", "damped_least_squares"],
):
    robot = panda_scene.assets["robot"]
    chain = robot.kinematic_chains["arm"]

    q_current = _current_chain_q(robot)
    current_pose = chain.compute_FK_b(q=q_current)
    q_solved = chain.compute_joint_position_targets_differential_ik_b(
        q_current=q_current,
        current_pose=current_pose,
        target_pose=current_pose,
        solver=solver,
    )

    assert q_solved is not None
    _assert_vec_close(q_solved, q_current, tol=5e-5)


@pytest.mark.parametrize("solver", ["pseudoinverse", "damped_least_squares"])
def test_kinematic_chain_velocity_differential_ik_zero_twist_returns_zero_joint_velocities(
    panda_scene,
    solver: Literal["pseudoinverse", "damped_least_squares"],
):
    robot = panda_scene.assets["robot"]
    chain = robot.kinematic_chains["arm"]
    q_current = _current_chain_q(robot)

    q_dot = chain.compute_joint_velocity_targets_differential_ik_b(
        q_current=q_current,
        target_twist=[0.0] * 6,
        solver=solver,
    )

    assert q_dot is not None
    _assert_vec_close(q_dot, [0.0] * len(q_current), tol=1e-8)


def test_kinematic_chain_velocity_differential_ik_rejects_invalid_twist_shape(panda_scene):
    robot = panda_scene.assets["robot"]
    chain = robot.kinematic_chains["arm"]

    with pytest.raises(ValueError, match="target_twist.*6-element"):
        chain.compute_joint_velocity_targets_differential_ik_b(
            q_current=_current_chain_q(robot),
            target_twist=[0.0] * 3,
        )

import math
from typing import Sequence

import pytest

pytest.importorskip("agx", reason="AGX Dynamics bindings are required for kinematic chain tests.")

from agxcave.agxenvs.assets.articulation import Articulation
from agxcave.agxenvs.assets.Franka.franka_cfg import FRANKA_PANDA_CFG
from agxcave.agxenvs.assets.asset_cfg import AssetBaseCfg
from agxcave.agxenvs.assets.kinematic_chain import KinematicChain
from agxcave.agxenvs.scene import InteractiveScene, InteractiveSceneCfg
from agxcave.agxenvs.utils.configclass import configclass


@configclass
class _SceneCfg(InteractiveSceneCfg):
    robot: AssetBaseCfg = FRANKA_PANDA_CFG


@pytest.fixture()
def panda_scene(simulation, application):
    scene = InteractiveScene(
        cfg=_SceneCfg(),
        sim=simulation,
        app=application,
        root=application.getSceneRoot(),
    )
    scene.reset()
    return scene


def _current_chain_q(robot) -> list[float]:
    joint_names = tuple(
        joint.getName().removeprefix(f"{robot.cfg.model_name}.") for joint in robot.kinematic_chain.controllable_joints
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
    chain = robot.kinematic_chain

    assert len(chain.controllable_joints) == chain.agx_chain.getNumJoints()


def test_articulation_kinematic_chain_property_exposes_configured_chain(panda_scene):
    robot = panda_scene.assets["robot"]

    assert isinstance(robot.kinematic_chain, KinematicChain)


def test_articulation_kinematic_chain_property_raises_when_missing():
    robot = object.__new__(Articulation)
    robot._kinematic_chain = None

    with pytest.raises(RuntimeError, match="does not have a kinematic chain configured"):
        _ = robot.kinematic_chain


def test_kinematic_chain_fk_world_matches_panda_ee_frame(panda_scene):
    robot = panda_scene.assets["robot"]
    chain = robot.kinematic_chain

    q_current = _current_chain_q(robot)
    rot_w_fk, pos_w_fk = chain.compute_FK_w(q_current)
    ee_frame = robot.get_observer_frame(robot.cfg.ee_frame_name)
    rot_w_actual = tuple(ee_frame.getRotation())
    pos_w_actual = tuple(ee_frame.getPosition())

    _assert_quat_close(tuple(rot_w_fk), rot_w_actual, tol=5e-3)
    _assert_vec_close(tuple(pos_w_fk), pos_w_actual, tol=5e-3)


def test_kinematic_chain_ik_round_trip_from_current_fk_pose(panda_scene):
    robot = panda_scene.assets["robot"]
    chain = robot.kinematic_chain

    q_current = _current_chain_q(robot)
    rot_b, pos_b = chain.compute_FK_b(q_current)
    q_solved = chain.compute_IK_b(q_current=q_current, p_target=pos_b, rot_target=rot_b)

    assert q_solved is not None
    assert len(q_solved) == len(q_current)
    _assert_vec_close(q_solved, q_current, tol=5e-2)

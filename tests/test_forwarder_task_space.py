"""Exercise the registered task with real AGX joints, signals, and physics."""

import os
from collections.abc import Generator
from typing import cast

import numpy as np
import pytest

if "AGX_DIR" not in os.environ:
    pytest.skip(
        "Source the AGX Dynamics environment before running forwarder integration tests.", allow_module_level=True
    )

import gymnasium as gym
import torch

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895 import Forwarder895
from agxcave.agxenvs.managers.action_manager import ActionAcceptance
from agxcave.agxenvs.mdp.actions.task_space_actions import TaskSpaceLinearVelocityAction
from agxcave.agxenvs.relaxation_cfg import RelaxedBodyCfg
from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.utils.openplx import get_agx_name
from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg
from agxcave.agxtasks import agxcave_task_id


@pytest.fixture
def forwarder_task_env() -> Generator[ManagerBasedEnv, None, None]:
    task_id = agxcave_task_id("Forwarder-Grasping-Task-Space")
    cfg = parse_env_cfg(task_id, headless=True, render_interval=0)
    cfg.seed = 7
    # Exercise free-space motion without random log contacts resisting the jaws.
    cfg.scene.log_pile.position = (20.0, 20.0, 0.0)
    # Leave room in both directions instead of starting at the extension stop.
    cfg.scene.robot.init_state.joint_pos["extension_prismatic_joint"] = -1.0
    # The task's default relaxation checks only FrontFrame. The crane can still
    # be moving when that body settles, obscuring the small commanded motion.
    cfg.scene.robot.relaxation.bodies = (
        RelaxedBodyCfg(body="FrontFrame", max_linear_velocity=0.01, max_angular_velocity=0.01),
        RelaxedBodyCfg(body="CraneExtension", max_linear_velocity=0.01, max_angular_velocity=0.01),
    )
    cfg.scene.reset_relaxation.max_steps = 1200
    cfg.scene.reset_relaxation.stable_steps = 10
    env = None
    try:
        env = gym.make(task_id, cfg=cfg)
        env.reset(seed=7)
        yield cast(ManagerBasedEnv, env.unwrapped)
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            # Construction may fail after acquiring the process-wide context.
            if SimulationContext._singleton is not None:
                SimulationContext._singleton.close()


def _tip_position_b(robot: Forwarder895) -> np.ndarray:
    chain = robot.kinematic_chains["crane_tip"]
    tip = robot.get_rigid_body("CraneExtension")
    relative_transform = tip.getFrame().getMatrix() * chain.base_transform_w.inverse()
    position = relative_transform.getTranslate()
    return np.array([position.x(), position.y(), position.z()])


@pytest.mark.parametrize("axis", [0, 1, 2], ids=["x", "y", "z"])
def test_forwarder_cartesian_action_maps_cylinders_and_moves_tip(forwarder_task_env, axis):
    env = forwarder_task_env
    robot = cast(Forwarder895, env.scene.assets["robot"])
    action = cast(TaskSpaceLinearVelocityAction, env.action_manager.get_term("task_space_actions"))
    chain = robot.kinematic_chains["crane_tip"]
    interface = robot.joint_interface
    assert set(action.joint_names) == {
        "slew_hinge_joint",
        "boom_hinge_joint",
        "stick_hinge_joint",
        "extension_prismatic_joint",
    }
    assert env.action_space.shape == (5,)

    command = np.zeros(5, dtype=np.float32)
    command[axis] = 0.2
    q = [interface.joints[name].affine.inv_map(interface.joints[name].position) for name in action.joint_names]
    jacobian = chain.compute_jacobian(q)
    assert jacobian is not None
    velocity = command[:3] * np.array(env.cfg.actions.task_space_actions.scale)
    damping = env.cfg.actions.task_space_actions.method.damping_coefficient
    # Independent least-squares formulation of the damped translation solve.
    joint_velocities, *_ = np.linalg.lstsq(
        np.vstack((jacobian[:3], damping * np.eye(len(q)))),
        np.concatenate((velocity, np.zeros(len(q)))),
        rcond=None,
    )
    env.action_manager.process_action(torch.tensor(command, device=env.device))
    env.action_manager.apply_action()
    assert action.action_was_accepted == ActionAcceptance.ACCEPTED

    for hinge, cylinder in (
        ("boom_hinge_joint", "boom_prismatic_joint"),
        ("stick_hinge_joint", "stick_prismatic_joint"),
    ):
        angle = interface.joints[hinge].position
        polynomial = np.polynomial.Polynomial(robot.cfg.joint_mappings[hinge].coefficients)
        epsilon = 1e-5
        slope = (polynomial(angle + epsilon) - polynomial(angle - epsilon)) / (2.0 * epsilon)
        expected_velocity = slope * joint_velocities[action.joint_names.index(hinge)]
        assert interface.controllers[cylinder].target.velocity == pytest.approx(expected_velocity, abs=1e-8)

    initial_tip = _tip_position_b(robot)
    for _ in range(6):
        _, _, terminated, truncated, _ = env.step(command)
        assert not (terminated or truncated)
    displacement = _tip_position_b(robot) - initial_tip
    expected_displacement = velocity * (6 * env.step_dt)
    # Allow hydraulic/solver settling, but require motion in the commanded axis.
    assert displacement[axis] > 0.5 * expected_displacement[axis]
    np.testing.assert_allclose(displacement, expected_displacement, atol=0.02)


def test_forwarder_grapple_jaws_move_together_and_reset(forwarder_task_env):
    env = forwarder_task_env
    robot = cast(Forwarder895, env.scene.assets["robot"])
    interface = robot.joint_interface
    inner = interface.joints["grapple_grip_hinge_joint"].constraints.main.asHinge()
    outer_constraint = env.sim.getConstraint(get_agx_name(robot.openplx_result, "hinge_gripper_outer"))
    assert outer_constraint is not None
    outer = outer_constraint.asHinge()
    assert inner is not None and outer is not None
    initial_angles = np.array([inner.getAngle(), outer.getAngle()])
    initial_tip = _tip_position_b(robot)
    initial_joint_positions = interface.positions(robot.joint_names)
    # Move away from whichever range endpoint is closest, then reverse.
    direction = -1.0 if initial_angles[0] > -np.pi / 2 else 1.0
    for sign in (direction, -direction):
        before = np.array([inner.getAngle(), outer.getAngle()])
        command = np.array([0.0, 0.0, 0.0, sign * 0.5, 0.0], dtype=np.float32)
        for _ in range(6):
            _, _, terminated, truncated, _ = env.step(command)
            assert not (terminated or truncated)
            changes = np.array([inner.getAngle(), outer.getAngle()]) - before
            assert changes[0] == pytest.approx(changes[1], abs=0.01)
        assert sign * changes[0] > 0.1
        assert sign * changes[1] > 0.1

    # Leave nonzero crane and grapple targets to catch stale commands on reset.
    env.step(np.array([0.1, 0.1, 0.1, direction * 0.5, 0.5], dtype=np.float32))
    env.reset(seed=7)
    np.testing.assert_allclose([inner.getAngle(), outer.getAngle()], initial_angles, atol=0.02)
    np.testing.assert_allclose(_tip_position_b(robot), initial_tip, atol=0.03)
    assert interface.positions(robot.joint_names) == pytest.approx(initial_joint_positions, abs=0.02)
    for controller in interface.controllers.values():
        assert controller.target.velocity == 0.0
    np.testing.assert_array_equal(env.action_manager.action.cpu().numpy(), np.zeros(5))

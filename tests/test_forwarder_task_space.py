"""Check physical task-space motion through the registered forwarder task."""

import os
from collections.abc import Generator
from typing import cast

import numpy as np
import pytest

if "AGX_DIR" not in os.environ:
    pytest.skip(
        "Source the AGX Dynamics environment before running forwarder integration tests.", allow_module_level=True
    )

import agx
import gymnasium as gym
import torch

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.assets.joint_mapping_cfg import PolynomialJointMappingCfg
from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.managers.action_manager import ActionAcceptance
from agxcave.agxenvs.mdp.actions.boom_tip_actions import BoomTipVelocityAction
from agxcave.agxenvs.relaxation_cfg import RelaxedBodyCfg
from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg
from agxcave.agxtasks import agxcave_task_id
from agxcave.agxtasks.forwarder.log_grasping.config.log_grasping_cfg import (
    LogGraspingBoomTipControlEnvCfg,
)


@pytest.fixture
def forwarder_task_env() -> Generator[ManagerBasedEnv, None, None]:
    task_id = agxcave_task_id("Forwarder-Grasping-Boom-Tip-Control")
    cfg: LogGraspingBoomTipControlEnvCfg = cast(
        LogGraspingBoomTipControlEnvCfg, parse_env_cfg(task_id, headless=True, render_interval=0)
    )
    cfg.seed = 7
    # Exercise free-space motion without random log contacts resisting the jaws.
    cfg.scene.log_pile.position = (20.0, 20.0, 0.0)
    cfg.scene.log_pile.relaxation.enabled = False
    # Leave room in both directions instead of starting at the extension stop.
    joint_pos = cfg.scene.robot.init_state.joint_pos
    assert joint_pos is not None
    joint_pos["extension_prismatic_joint"] = -1.0
    # The task's default relaxation checks only FrontFrame. The crane can still
    # be moving when that body settles, obscuring the small commanded motion.
    cfg.scene.robot.relaxation.bodies = (
        RelaxedBodyCfg(body="FrontFrame", max_linear_velocity=0.01, max_angular_velocity=0.01),
        RelaxedBodyCfg(body="CraneExtension", max_linear_velocity=0.01, max_angular_velocity=0.01),
    )
    cfg.scene.reset_relaxation.max_steps = 1200
    cfg.scene.reset_relaxation.stable_steps = 10
    cfg.scene.reset_relaxation.fail_on_unstable = True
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


def _slew_frame_b(robot: Articulation) -> agx.AffineMatrix4x4:
    slew = robot.joint_interface.joints["slew_hinge_joint"].constraints.main
    frame = slew.getAttachment(0).getFrame().getMatrix()
    body = slew.getBodyAt(0)
    if body is not None:
        frame = frame * body.getFrame().getMatrix()
    return frame * robot.kinematic_chains["crane_tip"].base_transform_w.inverse()


def _tip_cylindrical_position(robot: Articulation) -> np.ndarray:
    chain = robot.kinematic_chains["crane_tip"]
    tip = robot.get_rigid_body("CraneExtension")
    relative_transform = tip.getFrame().getMatrix() * chain.base_transform_w.inverse()
    position = _slew_frame_b(robot).inverse().transformPoint(relative_transform.getTranslate())
    slew = robot.joint_interface.joints["slew_hinge_joint"]
    return np.array([np.hypot(position.x(), position.y()), slew.affine.inv_map_position(slew.position), position.z()])


@pytest.mark.parametrize("axis", [0, 1, 2], ids=["radial", "slew", "vertical"])
def test_forwarder_boom_tip_action_maps_cylinders_and_moves_tip(forwarder_task_env, axis):
    env = forwarder_task_env
    robot = env.scene.articulations["robot"]
    action = cast(BoomTipVelocityAction, env.action_manager.get_term("task_space_actions"))
    assert isinstance(action, BoomTipVelocityAction)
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
    q = [interface.joints[name].affine.inv_map_position(interface.joints[name].position) for name in action.joint_names]
    jacobian = chain.compute_jacobian(q)
    assert jacobian is not None
    velocity = command[:3] * np.array(env.cfg.actions.task_space_actions.scale)
    damping = env.cfg.actions.task_space_actions.method.damping_coefficient
    # Convert radial/vertical commands to the base frame, independently of the action.
    frame = _slew_frame_b(robot)
    z_axis = np.array(list(frame.transformVector(agx.Vec3.Z_AXIS())))
    _, tip_b = chain.compute_FK_b(q)
    radial = np.array(list(tip_b - frame.getTranslate()))
    radial -= np.dot(radial, z_axis) * z_axis
    radial /= np.linalg.norm(radial)
    linear_velocity = velocity[0] * radial + velocity[2] * z_axis

    # Slew is commanded directly and excluded from the radial/vertical IK solve.
    slew_index = action.joint_names.index("slew_hinge_joint")
    remaining_indices = [index for index in range(len(q)) if index != slew_index]
    remaining_jacobian = jacobian[:3, remaining_indices]
    joint_velocities = np.zeros(len(q))
    joint_velocities[slew_index] = velocity[1]
    joint_velocities[remaining_indices], *_ = np.linalg.lstsq(
        np.vstack((remaining_jacobian, damping * np.eye(len(remaining_indices)))),
        np.concatenate((linear_velocity, np.zeros(len(remaining_indices)))),
        rcond=None,
    )
    env.action_manager.process_action(torch.tensor(command, device=env.device))
    env.action_manager.apply_action()
    assert action.action_was_accepted == ActionAcceptance.ACCEPTED
    assert interface.controllers["slew_hinge_joint"].target.velocity == pytest.approx(velocity[1])

    for hinge, cylinder in (
        ("boom_hinge_joint", "boom_prismatic_joint"),
        ("stick_hinge_joint", "stick_prismatic_joint"),
    ):
        angle = interface.joints[hinge].position
        mapping = robot.cfg.joint_mappings[hinge]
        assert isinstance(mapping, PolynomialJointMappingCfg)
        polynomial = np.polynomial.Polynomial(mapping.coefficients)
        epsilon = 1e-5
        slope = (polynomial(angle + epsilon) - polynomial(angle - epsilon)) / (2.0 * epsilon)
        expected_velocity = slope * joint_velocities[action.joint_names.index(hinge)]
        assert interface.controllers[cylinder].target.velocity == pytest.approx(expected_velocity, abs=1e-8)

    initial_tip = _tip_cylindrical_position(robot)
    for _ in range(6):
        _, _, terminated, truncated, _ = env.step(command)
        assert not (terminated or truncated)
    displacement = _tip_cylindrical_position(robot) - initial_tip
    expected_displacement = velocity * (6 * env.step_dt)
    # Allow hydraulic/solver settling, but require motion in the commanded axis.
    assert displacement[axis] > 0.5 * expected_displacement[axis]
    np.testing.assert_allclose(displacement, expected_displacement, atol=0.02)

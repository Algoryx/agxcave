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

import agx
import gymnasium as gym
import torch

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895 import Forwarder895
from agxcave.agxenvs.assets.joint_mapping_cfg import PolynomialJointMappingCfg
from agxcave.agxenvs.managers.action_manager import ActionAcceptance
from agxcave.agxenvs.mdp.actions.actions_cfg import BoomTipPositionActionCfg, BoomTipVelocityActionCfg
from agxcave.agxenvs.mdp.actions.boom_tip_actions import (
    BoomTipPositionAction,
    BoomTipVelocityAction,
)
from agxcave.agxenvs.mdp.actions.task_space_actions import (
    TaskSpaceLinearVelocityAction,
)
from agxcave.agxenvs.relaxation_cfg import RelaxedBodyCfg
from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.ui.teleoperation import Key, ThumbstickAxis
from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg
from agxcave.agxtasks import agxcave_task_id
from agxcave.agxtasks.forwarder.log_grasping.config.log_grasping_cfg import (
    LogGraspingCylindricalTaskSpaceEnvCfg,
    LogGraspingTaskSpaceEnvCfg,
)
from agxcave.agxtasks.forwarder.log_grasping.config.cylindrical_task_space_teleoperation_cfg import (
    JoystickTeleoperationCfg,
    KeyboardTeleoperationCfg,
)


def test_cylindrical_task_space_env_uses_cylindrical_velocity_action():
    cfg = LogGraspingCylindricalTaskSpaceEnvCfg()

    action_cfg = cfg.actions.task_space_actions
    assert action_cfg.class_type is BoomTipVelocityAction
    assert action_cfg.chain_name == "crane_tip"
    assert action_cfg.cylindrical_origin_joint_name == "slew_hinge_joint"
    assert action_cfg.cylindrical_origin_attachment_index == 1
    assert action_cfg.theta_joint_name == "slew_hinge_joint"
    assert action_cfg.method.task_space_components == ("linear",)


def test_cylindrical_task_space_env_is_registered():
    task_id = agxcave_task_id("Forwarder-Grasping-Cylindrical-Task-Space")

    spec = gym.spec(task_id)

    assert spec.kwargs["env_cfg_entry_point"].endswith("LogGraspingCylindricalTaskSpaceEnvCfg")
    assert spec.kwargs["teleoperation_cfg_entry_point"].endswith("cylindrical_task_space_teleoperation_cfg")


def test_cylindrical_task_space_joystick_mapping_uses_r_theta_and_z():
    mapping = JoystickTeleoperationCfg().joystick_control.action_mappings["task_space_actions"]

    assert mapping.r.axis == ThumbstickAxis.L3_X
    assert mapping.theta.magnitude == 1.0
    assert mapping.z.axis == ThumbstickAxis.L3_Y


def test_cylindrical_task_space_keyboard_mapping_uses_r_theta_and_z():
    mapping = KeyboardTeleoperationCfg().keyboard_control.action_mappings["task_space_actions"]

    assert mapping.r.key_increase == Key.KEY_2
    assert mapping.theta.key_increase == Key.KEY_4
    assert mapping.z.key_increase == Key.KEY_6


def test_forwarder_visualizes_rear_frame_observer(forwarder_task_env):
    robot = cast(Forwarder895, forwarder_task_env.scene.assets["robot"])

    assert robot.rear_frame_observer.getRigidBody() == robot.rear_frame


@pytest.fixture
def forwarder_task_env() -> Generator[ManagerBasedEnv, None, None]:
    task_id = agxcave_task_id("Forwarder-Grasping-Task-Space")
    cfg: LogGraspingTaskSpaceEnvCfg = cast(
        LogGraspingTaskSpaceEnvCfg, parse_env_cfg(task_id, headless=True, render_interval=0)
    )
    cfg.seed = 7
    # Exercise free-space motion without random log contacts resisting the jaws.
    cfg.scene.log_pile.position = (20.0, 20.0, 0.0)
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


def test_forwarder_boom_tip_radial_velocity_after_slewing(forwarder_task_env, monkeypatch):
    env = forwarder_task_env
    action = BoomTipVelocityAction(
        BoomTipVelocityActionCfg(
            asset_name="robot",
            chain_name="crane_tip",
            cylindrical_origin_joint_name="slew_hinge_joint",
            cylindrical_origin_attachment_index=1,
            theta_joint_name="slew_hinge_joint",
        ),
        env,
    )
    q_initial = action._get_current_q()
    origin = np.array(list(action._cylindrical_frame_b().getTranslate()))
    # Independent world-vertical direction expressed in the chain base frame.
    base = action._asset.get_rigid_body("RearFrame").getFrame()
    vertical = np.array(list(base.transformVectorToLocal(agx.Vec3.Z_AXIS())))
    action.process_actions(torch.tensor([0.25, 0.0, 0.0], device=env.device))
    for delta in (0.0, 0.5, 0.8, 1.5):
        q = list(q_initial)
        q[action._theta_joint_index] += delta
        monkeypatch.setattr(action, "_get_current_q", lambda: q)
        action.apply_actions()
        velocities = action._ik_method.compute_joint_targets(q_current=q, target=action._target)
        assert velocities is not None
        jacobian = action._chain.compute_jacobian(q)
        assert jacobian is not None
        offset = np.array(list(action._chain.compute_FK_b(q)[1])) - origin
        radial = offset - vertical * (offset @ vertical)
        radial /= np.linalg.norm(radial)
        achieved_radial_speed = radial @ jacobian[:3] @ velocities
        assert achieved_radial_speed == pytest.approx(0.25, rel=0.1)


@pytest.mark.parametrize("attachment_index", [0, 1])
def test_forwarder_cylindrical_reference_matches_fk_slew_axis(forwarder_task_env, attachment_index):
    action = BoomTipVelocityAction(
        BoomTipVelocityActionCfg(
            asset_name="robot",
            chain_name="crane_tip",
            cylindrical_origin_joint_name="slew_hinge_joint",
            cylindrical_origin_attachment_index=attachment_index,
            theta_joint_name="slew_hinge_joint",
        ),
        forwarder_task_env,
    )
    q = action._get_current_q()
    jacobian = action._chain.compute_jacobian(q)
    assert jacobian is not None
    omega = jacobian[3:, action._theta_joint_index]
    axis = omega / np.linalg.norm(omega)
    position = np.array(list(action._chain.compute_FK_b(q)[1]))
    # The slew Jacobian column identifies its axis line independently of attachments.
    axis_point = position - np.cross(jacobian[:3, action._theta_joint_index], omega) / (omega @ omega)
    origin = np.array(list(action._cylindrical_frame_b().getTranslate()))
    reference_z = np.array(list(action._cylindrical_frame_b().transformVector(agx.Vec3.Z_AXIS())))
    assert abs(reference_z @ axis) > 0.9999
    assert np.linalg.norm(np.cross(origin - axis_point, axis)) < 0.005


def test_forwarder_boom_tip_position_targets_converge(forwarder_task_env):
    action = BoomTipPositionAction(
        BoomTipPositionActionCfg(
            asset_name="robot",
            chain_name="crane_tip",
            cylindrical_origin_joint_name="slew_hinge_joint",
            cylindrical_origin_attachment_index=1,
            theta_joint_name="slew_hinge_joint",
            use_relative_targets=True,
        ),
        forwarder_task_env,
    )
    for command in ([0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.5, 0.5, 0.0]):
        action.process_actions(torch.tensor(command, device=action.device))
        q = action._get_current_q()
        for _ in range(50):
            candidate = action._ik_method.compute_joint_targets(q_current=q, target=action._target)
            assert candidate is not None
            q = candidate
        actual = np.array(list(action._chain.compute_FK_b(q)[1]))
        target = np.array(list(action._target.remaining_task_target[1]))
        assert np.linalg.norm(actual - target) < 0.001
        assert q[action._theta_joint_index] == pytest.approx(
            action._target.fixed_joint_targets[action._theta_joint_index]
        )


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
        mapping = robot.cfg.joint_mappings[hinge]
        assert isinstance(mapping, PolynomialJointMappingCfg)
        polynomial = np.polynomial.Polynomial(mapping.coefficients)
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

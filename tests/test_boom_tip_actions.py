"""Boom-tip position and velocity actions with real AGX scene objects."""

import math

import numpy as np
import pytest

pytest.importorskip("agx", reason="AGX Dynamics bindings are required for boom-tip action tests.")

import agx
import torch

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.control.controllers.controller_base import CommandMode
from agxcave.agxenvs.managers.action_manager import ActionAcceptance
from agxcave.agxenvs.mdp.actions.actions_cfg import BoomTipPositionActionCfg, BoomTipVelocityActionCfg
from agxcave.agxenvs.mdp.actions.boom_tip_actions import BoomTipPositionAction, BoomTipVelocityAction
from agxcave.agxenvs.utils import agx_math


@pytest.mark.parametrize("position", [agx.Vec3(-3.0, 4.0, -2.0), agx.Vec3(0.0, 0.0, 1.0)])
def test_boom_tip_current_cylindrical_position_uses_reference_frame_and_swing_joint(
    panda_action_env, monkeypatch, position
):
    action = BoomTipPositionAction(
        BoomTipPositionActionCfg(asset_name="robot", chain_name="arm", swing_joint_name="panda_joint3"),
        panda_action_env,
    )
    reference = agx.AffineMatrix4x4(agx.Quat(0.7, agx.Vec3.Y_AXIS()), agx.Vec3(1.0, -2.0, 3.0))
    q = [0.0] * action._num_joints
    q[action._theta_joint_index] = 7.2
    monkeypatch.setattr(action, "_get_current_q", lambda: q)
    monkeypatch.setattr(action, "_cylindrical_frame_b", lambda: reference)
    monkeypatch.setattr(action._chain, "compute_FK_b", lambda q: (agx.Quat(), reference.transformPoint(position)))

    assert tuple(action.current_cylindrical_position) == pytest.approx(
        [math.hypot(position.x(), position.y()), 7.2, position.z()]
    )


@pytest.mark.parametrize(
    ("use_relative_targets", "command", "current_position", "origin_position", "expected_position"),
    [
        (False, [2.0, 0.5 * math.pi, 0.3], agx.Vec3(0.4, 0.1, 0.2), agx.Vec3(0.5, 0.0, 0.0), [0.5, 2.0, 0.3]),
        (True, [0.5, 0.5 * math.pi, 0.1], agx.Vec3(1.0, 0.0, 0.2), agx.Vec3(), [0.0, 1.5, 0.3]),
    ],
)
def test_boom_tip_position_action_converts_absolute_and_relative_targets(
    panda_action_env: ManagerBasedEnv,
    monkeypatch: pytest.MonkeyPatch,
    use_relative_targets: bool,
    command: list[float],
    current_position: agx.Vec3,
    origin_position: agx.Vec3,
    expected_position: list[float],
):
    action = BoomTipPositionAction(
        BoomTipPositionActionCfg(
            asset_name="robot",
            chain_name="arm",
            swing_joint_name="panda_joint1",
            scale=1.0,
            use_relative_targets=use_relative_targets,
        ),
        panda_action_env,
    )
    rotation = agx_math.quat_from_angle_axis(agx.Vec3(0.1, 0.2, 0.3))
    monkeypatch.setattr(action, "_get_current_q", lambda: [0.0] * action._num_joints)
    # FK rotates around the selected origin as the direct slew coordinate changes.
    radius = math.hypot(current_position.x() - origin_position.x(), current_position.y() - origin_position.y())
    height = current_position.z() - origin_position.z()
    monkeypatch.setattr(
        action._chain,
        "compute_FK_b",
        lambda q: (rotation, origin_position + agx.Vec3(radius * math.cos(q[0]), radius * math.sin(q[0]), height)),
    )
    monkeypatch.setattr(action, "_cylindrical_frame_b", lambda: agx.AffineMatrix4x4(agx.Quat(), origin_position))

    action.process_actions(torch.tensor(command, device=action.device))

    target_rotation, target_position = action._target.remaining_task_target
    assert tuple(target_rotation) == pytest.approx(tuple(rotation), abs=1e-7)
    assert tuple(target_position) == pytest.approx(expected_position, abs=1e-7)


@pytest.mark.parametrize("attachment", ["rotated_body", "translated_body", "world"])
def test_boom_tip_reference_includes_attachment_body_transform(panda_action_env, monkeypatch, attachment):
    action = BoomTipPositionAction(
        BoomTipPositionActionCfg(
            asset_name="robot",
            chain_name="arm",
            swing_joint_name="panda_joint1",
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
        bodies[1].setRotation(agx.Quat(-0.5 if attachment == "rotated_body" else 0.0, agx.Vec3.Y_AXIS()))
    expected_world = agx.Frame(agx.AffineMatrix4x4(agx.Quat(0.3, agx.Vec3.Z_AXIS()), agx.Vec3(3.0, 1.0, 5.0)))
    frames = [
        agx.Frame(expected_world.getMatrix() * body.getFrame().getMatrix().inverse())
        if body is not None
        else agx.Frame(expected_world.getMatrix())
        for body in bodies
    ]
    hinge = agx.Hinge(bodies[0], frames[0], bodies[1], frames[1])
    monkeypatch.setattr(action, "_swing_constraint", hinge)
    vector = agx.Vec3(0.2, -0.4, 0.7)
    for displacement in (agx.Vec3(), agx.Vec3(0.5, -1.0, 2.0)):
        if bodies[1] is not None:
            # Move both sides together so their attachment anchors stay aligned.
            for body in bodies:
                body.setPosition(body.getPosition() + displacement)
            expected_world.setTranslate(expected_world.getTranslate() + displacement)
        expected_origin = base.getFrame().transformPointToLocal(expected_world.getTranslate())
        expected_vector = base.getFrame().transformVectorToLocal(expected_world.transformVectorToWorld(vector))
        reference = action._cylindrical_frame_b()
        assert tuple(reference.getTranslate()) == pytest.approx(tuple(expected_origin))
        assert tuple(reference.transformVector(vector)) == pytest.approx(tuple(expected_vector))
        assert tuple(reference.inverse().transformVector(expected_vector)) == pytest.approx(tuple(vector))


@pytest.mark.parametrize(
    "cfg_type,env_fixture,chain,theta_joint",
    [
        (BoomTipVelocityActionCfg, "forwarder_action_env", "crane_tip", "boom_hinge_joint"),
        (BoomTipPositionActionCfg, "panda_action_env", "arm", "panda_joint3"),
    ],
)
def test_boom_tip_action_initializes_target_once_with_resolved_theta_joint(
    request, monkeypatch, cfg_type, env_fixture, chain, theta_joint
):
    action_env = request.getfixturevalue(env_fixture)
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
            chain_name=chain,
            swing_joint_name=theta_joint,
        ),
        action_env,
    )
    assert action._swing_constraint == action._asset.joint_interface.joints[theta_joint].constraints.main
    theta_index = action.joint_names.index(theta_joint)
    expected_theta = 0.0 if cfg_type is BoomTipVelocityActionCfg else action._get_current_q()[theta_index]
    assert theta_index != 0
    assert len(targets) == 1
    assert action._target.fixed_joint_targets == {theta_index: expected_theta}
    action.reset()
    assert len(targets) == 2
    assert action._target.fixed_joint_targets == {theta_index: expected_theta}


def test_boom_tip_velocity_action_converts_target_to_cartesian_velocity(
    forwarder_action_env: ManagerBasedEnv,
    monkeypatch: pytest.MonkeyPatch,
):
    action = BoomTipVelocityAction(
        BoomTipVelocityActionCfg(
            asset_name="robot",
            chain_name="crane_tip",
            swing_joint_name="slew_hinge_joint",
            scale=1.0,
        ),
        forwarder_action_env,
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
    forwarder_action_env: ManagerBasedEnv,
    monkeypatch: pytest.MonkeyPatch,
):
    action = BoomTipVelocityAction(
        BoomTipVelocityActionCfg(
            asset_name="robot",
            chain_name="crane_tip",
            swing_joint_name="slew_hinge_joint",
            scale=1.0,
        ),
        forwarder_action_env,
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
    action.process_actions(torch.zeros(action.action_dim, device=action.device))
    action.apply_actions()
    assert tuple(action._target.remaining_task_target[0]) == pytest.approx([0.0, 0.0, 0.0])


def test_boom_tip_velocity_action_commands_only_theta_joint_for_pure_theta_command(
    forwarder_action_env: ManagerBasedEnv, monkeypatch: pytest.MonkeyPatch
):
    action = BoomTipVelocityAction(
        BoomTipVelocityActionCfg(
            asset_name="robot",
            chain_name="crane_tip",
            swing_joint_name="slew_hinge_joint",
            scale=1.0,
        ),
        forwarder_action_env,
    )
    joint_targets: list[dict[str, float]] = []
    monkeypatch.setattr(action, "_cylindrical_frame_b", lambda: agx.AffineMatrix4x4(agx.Quat(), agx.Vec3()))
    # Slew-only control must also work when the radial direction is undefined.
    monkeypatch.setattr(action._chain, "compute_FK_b", lambda q: (agx.Quat(), agx.Vec3()))
    set_velocity_target = action._asset.set_joint_velocity_target

    def capture_velocity_target(target):
        joint_targets.append(target)
        set_velocity_target(target)

    monkeypatch.setattr(action._asset, "set_joint_velocity_target", capture_velocity_target)

    command = torch.tensor([0.0, 0.3, 0.0], device=action.device)
    action.process_actions(command)
    action.apply_actions()

    assert action.action_was_accepted == ActionAcceptance.ACCEPTED
    assert joint_targets == [
        {
            name: joint.affine.scale * (command[1].item() if name == "slew_hinge_joint" else 0.0)
            for name, joint in action._joints.items()
        }
    ]
    for name in ("slew_hinge_joint", "boom_prismatic_joint", "stick_prismatic_joint", "extension_prismatic_joint"):
        controller = action._asset.joint_interface.controllers[name]
        expected_velocity = joint_targets[0]["slew_hinge_joint"] if name == "slew_hinge_joint" else 0.0
        assert controller.command_mode == CommandMode.VELOCITY
        assert controller.target.position is None
        assert controller.target.velocity == pytest.approx(expected_velocity)


@pytest.mark.parametrize("joint_scale", [1.0, 2.0])
def test_boom_tip_velocity_action_preserves_slew_speed_with_affine_scaling(
    forwarder_action_env: ManagerBasedEnv, monkeypatch: pytest.MonkeyPatch, joint_scale: float
):
    action = BoomTipVelocityAction(
        BoomTipVelocityActionCfg(
            asset_name="robot",
            chain_name="crane_tip",
            swing_joint_name="slew_hinge_joint",
        ),
        forwarder_action_env,
    )
    joint = action._asset.joint_interface.joints["slew_hinge_joint"]
    monkeypatch.setattr(joint.affine, "scale", joint_scale)
    command = torch.tensor([0.0, 0.3, 0.0], device=action.device)

    action.process_actions(command)
    action.apply_actions()

    controller = action._asset.joint_interface.controllers["slew_hinge_joint"]
    assert controller.command_mode == CommandMode.VELOCITY
    # Changing interface units must not change the native actuator speed.
    assert controller.compute() == pytest.approx(command[1].item() * joint.control_sign)


def test_boom_tip_position_action_converts_cylindrical_target_and_directly_targets_theta(
    panda_action_env: ManagerBasedEnv,
    monkeypatch: pytest.MonkeyPatch,
):
    action = BoomTipPositionAction(
        BoomTipPositionActionCfg(
            asset_name="robot",
            chain_name="arm",
            swing_joint_name="panda_joint1",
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
    assert tuple(target_rotation) == pytest.approx(tuple(rotation), abs=1e-7)
    assert tuple(target_position) == pytest.approx([0.5, 2.0, 0.3])


def test_boom_tip_position_action_uses_fk_slew_sign_and_offset(
    panda_action_env: ManagerBasedEnv,
    monkeypatch: pytest.MonkeyPatch,
):
    action = BoomTipPositionAction(
        BoomTipPositionActionCfg(
            asset_name="robot",
            chain_name="arm",
            swing_joint_name="panda_joint1",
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
            swing_joint_name="panda_joint1",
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
            swing_joint_name="panda_joint1",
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


@pytest.mark.parametrize("velocity", [0.3, 0.0, None], ids=["moving", "stopped", "ik_failure"])
def test_boom_tip_velocity_action_ignores_affine_position_offsets(
    forwarder_action_env: ManagerBasedEnv,
    monkeypatch: pytest.MonkeyPatch,
    velocity: float | None,
):
    cfg = BoomTipVelocityActionCfg(
        asset_name="robot",
        chain_name="crane_tip",
        swing_joint_name="slew_hinge_joint",
    )
    action = BoomTipVelocityAction(cfg, forwarder_action_env)
    targets: list[dict[str, float]] = []
    for index, joint in enumerate(action._joints.values()):
        monkeypatch.setattr(joint.affine, "scale", 2.0 if index % 2 == 0 else -3.0)
        monkeypatch.setattr(joint.affine, "offset", 5.0 + index)
    candidate: list[float] | None = None if velocity is None else [velocity] * action._num_joints
    monkeypatch.setattr(action._ik_method, "compute_joint_targets", lambda **_: candidate)
    monkeypatch.setattr(action._asset, "set_joint_velocity_target", targets.append)

    action.process_actions(torch.zeros(action.action_dim, device=action.device))
    action.apply_actions()

    expected_velocity = 0.0 if velocity is None else velocity
    assert targets == [
        {name: (2.0 if index % 2 == 0 else -3.0) * expected_velocity for index, name in enumerate(action.joint_names)}
    ]


def test_forwarder_boom_tip_radial_velocity_after_slewing(forwarder_action_env, monkeypatch):
    env = forwarder_action_env
    action = BoomTipVelocityAction(
        BoomTipVelocityActionCfg(
            asset_name="robot",
            chain_name="crane_tip",
            swing_joint_name="slew_hinge_joint",
        ),
        env,
    )
    q_initial = action._get_current_q()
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
        # For slew motion v = omega x offset. Thus v x omega points outward
        # from the actual slew axis, independently of the action's reference
        # frame and without assuming that the crane is upright.
        radial = np.cross(jacobian[:3, action._theta_joint_index], jacobian[3:, action._theta_joint_index])
        radial /= np.linalg.norm(radial)
        achieved_velocity = jacobian[:3] @ velocities
        # Allow the damped solve 10% of the commanded speed in vector error,
        # including any unwanted sideways or vertical motion.
        assert np.linalg.norm(achieved_velocity - 0.25 * radial) < 0.025


@pytest.mark.parametrize("slew_offset", [0.0, 0.5])
def test_forwarder_cylindrical_reference_matches_fk_slew_axis(forwarder_action_env, slew_offset):
    action = BoomTipVelocityAction(
        BoomTipVelocityActionCfg(
            asset_name="robot",
            chain_name="crane_tip",
            swing_joint_name="slew_hinge_joint",
        ),
        forwarder_action_env,
    )
    q = action._get_current_q()
    q[action._theta_joint_index] += slew_offset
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


@pytest.mark.parametrize(
    "command",
    ([0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.5, 0.5, 0.0], [0.0, 0.0, 0.25], [0.5, 0.5, 0.25]),
    ids=["radial", "slew", "radial_and_slew", "vertical", "combined"],
)
def test_forwarder_boom_tip_position_ik_converges(forwarder_action_env, command):
    action = BoomTipPositionAction(
        BoomTipPositionActionCfg(
            asset_name="robot",
            chain_name="crane_tip",
            swing_joint_name="slew_hinge_joint",
            use_relative_targets=True,
            scale=1.0,
        ),
        forwarder_action_env,
    )
    q_initial = action._get_current_q()
    initial_position = np.array(list(action._chain.compute_FK_b(q_initial)[1]))
    jacobian = action._chain.compute_jacobian(q_initial)
    assert jacobian is not None
    # Derive the cylindrical axis line from the Jacobian, independently of the
    # action's reference frame and generated target.
    omega = jacobian[3:, action._theta_joint_index]
    axis = omega / np.linalg.norm(omega)
    base = action._asset.get_rigid_body("RearFrame").getFrame()
    world_up_b = np.array(list(base.transformVectorToLocal(agx.Vec3.Z_AXIS())))
    if axis @ world_up_b < 0.0:
        axis = -axis
    origin = initial_position - np.cross(jacobian[:3, action._theta_joint_index], omega) / (omega @ omega)
    initial_offset = initial_position - origin
    initial_height = initial_offset @ axis
    initial_radius = np.linalg.norm(initial_offset - initial_height * axis)

    action.process_actions(torch.tensor(command, device=action.device))
    q = q_initial
    for _ in range(50):
        candidate = action._ik_method.compute_joint_targets(q_current=q, target=action._target)
        assert candidate is not None
        q = candidate
    actual = np.array(list(action._chain.compute_FK_b(q)[1]))
    target = np.array(list(action._target.remaining_task_target[1]))
    assert np.linalg.norm(actual - target) < 0.001
    offset = actual - origin
    height = offset @ axis
    radius = np.linalg.norm(offset - height * axis)
    assert radius - initial_radius == pytest.approx(command[0], abs=0.001)
    assert height - initial_height == pytest.approx(command[2], abs=0.001)
    assert q[action._theta_joint_index] == pytest.approx(q_initial[action._theta_joint_index] + command[1])

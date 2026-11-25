import os

import pytest

if "AGX_DIR" not in os.environ:
    pytest.skip("Source the AGX Dynamics environment before running this test.", allow_module_level=True)

import agx

from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import KOMATSU_EXCAVATOR_CFG
from agxcave.agxenvs.control.controllers import ImplicitJointControllerCfg
from agxcave.agxenvs.utils.cleanup import CleanupStack


def _pose(frame):
    # Copy scalar values so the baseline cannot alias mutable AGX transforms.
    matrix = frame.getMatrix()
    return tuple(matrix.getTranslate()), tuple(matrix.getRotate())


def _assert_pose(frame, expected):
    position, rotation = _pose(frame)
    assert position == pytest.approx(expected[0], abs=1e-8)
    # q and -q describe the same rotation.
    assert rotation == pytest.approx(expected[1], abs=1e-8) or rotation == pytest.approx(
        tuple(-value for value in expected[1]), abs=1e-8
    )


def _agx_quat_to_tuple(quaternion: agx.Quat):
    return (quaternion.x(), quaternion.y(), quaternion.z(), quaternion.w())


@pytest.mark.parametrize("locked_at_zero_speed", [False, True])
def test_excavator_reset_restores_configured_pose_and_constraints(sim_ctx, locked_at_zero_speed):
    commands = {"boom_right_hinge_joint": 0.1, "arm_hinge_joint": 0.2, "bucket_curl_hinge_joint": 0.3}

    # 1. Configure and load the excavator.
    cfg = KOMATSU_EXCAVATOR_CFG.copy()
    cfg.init_state.pos = (1.0, -2.0, 0.5)
    cfg.init_state.rot = _agx_quat_to_tuple(agx.Quat(0.3, agx.Vec3.Z_AXIS()))
    for controller_cfg in cfg.controllers.values():
        if isinstance(controller_cfg, ImplicitJointControllerCfg):
            controller_cfg.locked_at_zero_speed = locked_at_zero_speed

    sim = sim_ctx.sim
    sim.setUniformGravity(agx.Vec3())
    with CleanupStack() as cleanup:
        robot = cfg.class_type(cfg)
        cleanup.callback(robot.close)
        # 2. Verify and record the initial state.
        interface = robot.joint_interface
        assert cfg.init_state.joint_pos is not None
        for name, position in cfg.init_state.joint_pos.items():
            # AGX's closed-linkage reconfiguration solves the requested angles
            # approximately. Reset itself must restore that solved pose precisely.
            assert interface.position(name) == pytest.approx(position, abs=5e-3), name
        _assert_pose(robot.assembly.getFrame(), (cfg.init_state.pos, cfg.init_state.rot))

        bodies = robot._collect_bodies()
        body_poses = [_pose(body.getFrame()) for body in bodies]
        joint_positions = interface.positions(cfg.joint_names)
        constraints = [
            constraint.asConstraint1DOF()
            for constraint in robot._collect_constraints()
            if constraint.asConstraint1DOF() is not None
        ]
        assert constraints
        constraint_states = [(constraint.getAngle(), constraint.getEnable()) for constraint in constraints]
        locks = [constraint.getLock1D() for constraint in constraints if constraint.getLock1D() is not None]
        lock_states = [(lock.getEnable(), lock.getPosition()) for lock in locks]
        ranges = [constraint.getRange1D() for constraint in constraints if constraint.getRange1D() is not None]
        range_states = [(limit.getEnable(), limit.getRange().lower(), limit.getRange().upper()) for limit in ranges]
        motor_lock_settings = {
            name: joint.actuator_locked_at_zero_speed
            for name, joint in interface.actuated_joints.items()
            if joint.has_motor_actuator
        }

        # 3. Measure normal settling before testing resets.
        # The closed linkage relaxes even with no command and no gravity. Step 6
        # compares post-reset motion against this fresh-start relaxation behavior.
        for _ in range(30):
            sim.stepForward()
        relaxed_joint_positions = interface.positions(tuple(commands))
        robot.reset()

        # Repeat to catch holding references or delayed commands surviving an earlier reset.
        for _ in range(2):
            # 4. Move the joints and disturb the root state.
            robot.set_joint_velocity_target(commands)
            for _ in range(90):
                sim.stepForward()
            # Ensure joints moved.
            for name in commands:
                assert abs(interface.position(name) - joint_positions[name]) > 1e-3, name

            # Send zero-velocity commands and give time for the commands to reach the
            # motors and establish a held pose.
            robot.set_joint_velocity_target(dict.fromkeys(commands, 0.0))
            for _ in range(30):
                sim.stepForward()
            # Leave non-zero velocity targets queued so reset also has to clear controller history.
            robot.set_joint_velocity_target(commands)
            robot.set_root_pose((3.0, 1.0, 2.0), _agx_quat_to_tuple(agx.Quat(0.7, agx.Vec3.Z_AXIS())))
            robot.set_root_velocity((0.1, 0.2, 0.3), (0.2, 0.1, 0.3))

            timestamp = sim.getTimeStamp()

            # 5. Reset and verify the restored pose and constraint settings.
            robot.reset()
            _assert_pose(robot.assembly.getFrame(), (cfg.init_state.pos, cfg.init_state.rot))
            for body, pose in zip(bodies, body_poses, strict=True):
                _assert_pose(body.getFrame(), pose)
                assert body.getVelocity().length() == pytest.approx(0.0, abs=1e-10)
                assert body.getAngularVelocity().length() == pytest.approx(0.0, abs=1e-10)
            for name, position in joint_positions.items():
                assert interface.position(name) == pytest.approx(position, abs=1e-6), name
            for constraint, state in zip(constraints, constraint_states, strict=True):
                angle, enabled = state
                assert constraint.getAngle() == pytest.approx(angle, abs=1e-6), constraint.getName()
                assert constraint.getEnable() == enabled
            for lock, (enabled, position) in zip(locks, lock_states, strict=True):
                assert lock.getEnable() == enabled
                assert lock.getPosition() == pytest.approx(position)
            for limit, (enabled, lower, upper) in zip(ranges, range_states, strict=True):
                assert limit.getEnable() == enabled
                assert limit.getRange().lower() == pytest.approx(lower)
                assert limit.getRange().upper() == pytest.approx(upper)
            for name, enabled in motor_lock_settings.items():
                assert interface.joints[name].actuator_locked_at_zero_speed == enabled, name
            # Ensure the timestamp is not reset.
            assert sim.getTimeStamp() == timestamp

            # 6. Verify subsequent steps contain no stale commands or holding references.
            # Commands are published on the next simulation update. Keep checking past
            # the largest configured delay to detect commands left in delayed queues.
            for _ in range(30):
                for controller in interface.controllers.values():
                    assert controller.compute() == pytest.approx(0.0, abs=1e-10)
                sim.stepForward()
                for name in motor_lock_settings:
                    assert interface.joints[name].motor_actuator.getSpeed() == pytest.approx(0.0, abs=1e-10), name
            # A stale holding reference must not change fresh-start relaxation.
            # This relaxation after a reset should match the relaxation done in step 3.
            for name in commands:
                assert interface.position(name) == pytest.approx(relaxed_joint_positions[name], abs=5e-3), name

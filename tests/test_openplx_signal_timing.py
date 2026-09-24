import os

import pytest


if "AGX_DIR" not in os.environ:
    pytest.skip(
        "AGX Dynamics environment is not sourced; set AGX_DIR before running OpenPLX integration tests.",
        allow_module_level=True,
    )

import agx

from agxcave.agxenvs.control.controllers import CommandMode
from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.assets.Franka.franka import FRANKA_PANDA_CFG
from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.sim.simulation_cfg import SimulationCfg


def test_joint_interface_inputs_are_consumed_by_openplx_in_same_step():
    sim_ctx = SimulationContext(
        SimulationCfg(headless=True, render_interval=0),
        agx_args=None,
    )
    robot = None

    try:
        robot = Articulation(FRANKA_PANDA_CFG.copy())
        joint = robot.joint_interface.joints["panda_joint1"]
        actuator = joint.actuator

        assert isinstance(actuator, agx.LockController)

        robot.set_joint_position_target({"panda_joint1": 0.25})
        sim_ctx.step(render=False)

        assert actuator.getPosition() == pytest.approx(0.25)

        robot.set_joint_position_target({"panda_joint1": -0.15})
        sim_ctx.step(render=False)

        assert actuator.getPosition() == pytest.approx(-0.15)
    finally:
        if robot is not None:
            robot.close()
        sim_ctx.close()


def test_position_controller_targets_match_initialized_joint_pose_after_construction():
    sim_ctx = SimulationContext(
        SimulationCfg(headless=True, render_interval=0),
        agx_args=None,
    )
    robot = None

    try:
        cfg = FRANKA_PANDA_CFG.copy()
        robot = Articulation(cfg)

        assert cfg.init_state.joint_pos is not None
        for joint_name, expected_position in cfg.init_state.joint_pos.items():
            controller = robot.joint_interface.controllers[joint_name]
            if hasattr(controller, "source_controller"):
                continue
            assert controller.command_mode is CommandMode.POSITION
            assert controller.target.position == pytest.approx(expected_position, abs=1e-2)
            assert controller.target.velocity is None
            assert controller.target.effort is None
    finally:
        if robot is not None:
            robot.close()
        sim_ctx.close()

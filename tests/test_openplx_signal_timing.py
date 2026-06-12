import os

import pytest


if "AGX_DIR" not in os.environ:
    pytest.skip(
        "AGX Dynamics environment is not sourced; set AGX_DIR before running OpenPLX integration tests.",
        allow_module_level=True,
    )

import agx

from agxcave.agxenvs.assets.Franka.franka import FrankaPanda
from agxcave.agxenvs.assets.Franka.franka_cfg import FRANKA_PANDA_CFG
from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.sim.simulation_cfg import SimulationCfg


def test_joint_interface_inputs_are_consumed_by_openplx_in_same_step():
    sim_ctx = SimulationContext(
        SimulationCfg(headless=True, render_interval=0),
        agx_args=None,
    )

    try:
        robot = FrankaPanda(FRANKA_PANDA_CFG.copy())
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
        sim_ctx.close()

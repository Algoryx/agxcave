import os

import pytest


if "AGX_DIR" not in os.environ:
    pytest.skip(
        "AGX Dynamics environment is not sourced; set AGX_DIR before running Unitree asset integration tests.",
        allow_module_level=True,
    )

from agxcave.agxenvs.assets.unitree_g1.unitree_g1 import UNITREE_G1_CFG
from agxcave.agxenvs.assets.unitree_g1.unitree_g1_with_hand import UNITREE_G1_WITH_HAND_CFG
from agxcave.agxenvs.assets.unitree_h1.unitree_h1 import UNITREE_H1_CFG
from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.sim.simulation_cfg import SimulationCfg
from agxcave.agxenvs.utils.cleanup import CleanupStack


UNITREE_CONFIGS = pytest.mark.parametrize(
    "cfg",
    (UNITREE_H1_CFG, UNITREE_G1_CFG, UNITREE_G1_WITH_HAND_CFG),
    ids=("h1", "g1", "g1_with_hand"),
)

UNITREE_SIGNAL_CONFIGS = pytest.mark.parametrize(
    ("cfg", "has_output_signals"),
    (
        (UNITREE_H1_CFG, True),
        (UNITREE_G1_CFG, True),
        (UNITREE_G1_WITH_HAND_CFG, False),
    ),
    ids=("h1", "g1", "g1_with_hand"),
)


@UNITREE_CONFIGS
def test_unitree_articulations_load(cfg):
    with CleanupStack() as cleanup:
        sim_ctx = SimulationContext(
            SimulationCfg(headless=True, render_interval=0),
            agx_args=None,
        )
        cleanup.callback(sim_ctx.close)

        robot_cfg = cfg.copy()
        robot = robot_cfg.class_type(robot_cfg)
        cleanup.callback(robot.close)

        assert robot.model_name == robot_cfg.plx_cfg.model_name
        assert robot.get_rigid_body(robot_cfg.reference_body_name) is not None


@UNITREE_SIGNAL_CONFIGS
def test_unitree_articulations_expose_configured_joints_and_signals(cfg, has_output_signals):
    with CleanupStack() as cleanup:
        sim_ctx = SimulationContext(
            SimulationCfg(headless=True, render_interval=0),
            agx_args=None,
        )
        cleanup.callback(sim_ctx.close)

        robot_cfg = cfg.copy()
        robot = robot_cfg.class_type(robot_cfg)
        cleanup.callback(robot.close)

        assert set(robot_cfg.joint_names) <= robot.joint_interface.joints.keys()
        assert len(robot.joint_interface.signals.inputs) > 0
        assert bool(robot.joint_interface.signals.outputs) is has_output_signals

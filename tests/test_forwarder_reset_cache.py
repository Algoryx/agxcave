import os

import pytest


if "AGX_DIR" not in os.environ:
    pytest.skip(
        "AGX Dynamics environment is not sourced; set AGX_DIR before running OpenPLX integration tests.",
        allow_module_level=True,
    )

from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895 import Forwarder895
from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895_cfg import KOMATSU_FORWARDER_CFG
from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.sim.simulation_cfg import SimulationCfg
from agxcave.agxenvs.utils.cleanup import CleanupStack


def test_forwarder_reset_cache_includes_subclass_added_assembly_members():
    with CleanupStack() as cleanup:
        sim_ctx = SimulationContext(
            SimulationCfg(headless=True, render_interval=0),
            agx_args=None,
        )
        cleanup.callback(sim_ctx.close)

        robot = Forwarder895(KOMATSU_FORWARDER_CFG.copy())
        cleanup.callback(robot.close)

        load_body_names = {body.getName() for body in robot.loads}
        fresh_body_names = {body.getName() for body in robot._collect_bodies()}
        cached_body_names = {body.getName() for body in robot._bodies}
        assert load_body_names <= fresh_body_names

        fresh_constraint_count = len(robot._collect_constraints())
        cached_constraint_count = len(robot._constraints)
        missing_cached_load_bodies = load_body_names - cached_body_names

        assert not missing_cached_load_bodies and cached_constraint_count == fresh_constraint_count, (
            "Forwarder reset cache is stale after subclass setup: "
            f"missing cached load bodies={sorted(missing_cached_load_bodies)}, "
            f"cached constraints={cached_constraint_count}, "
            f"fresh constraints={fresh_constraint_count}."
        )

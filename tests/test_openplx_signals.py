import os
from collections.abc import Iterator
from copy import deepcopy

import pytest


if "AGX_DIR" not in os.environ:
    pytest.skip(
        "AGX Dynamics environment is not sourced; set AGX_DIR before running OpenPLX integration tests.",
        allow_module_level=True,
    )

from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895 import Forwarder895
from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895_cfg import KOMATSU_FORWARDER_CFG
from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.utils.cleanup import CleanupStack
from agxcave.agxenvs.utils.openplx import get_agx_name


@pytest.fixture
def forwarder(sim_ctx: SimulationContext) -> Iterator[Forwarder895]:
    with CleanupStack() as cleanup:
        robot = Forwarder895(deepcopy(KOMATSU_FORWARDER_CFG))
        cleanup.callback(robot.close)
        yield robot


def test_openplx_outputs_match_current_agx_state_after_each_step(forwarder: Forwarder895, sim_ctx: SimulationContext):
    signals = forwarder.joint_interface.signals
    slew = forwarder.joint_interface.joints["slew_hinge_joint"].constraints.main
    boom = forwarder.joint_interface.joints["boom_prismatic_joint"].constraints.main
    output_names = ("slew_angle", "slew_vel", "boom_cylinder_pos", "boom_cylinder_vel")
    assert signals.get_outputs(*output_names) == [None] * len(output_names)

    previous_values = None
    for velocity in (0.1, -0.15, 0.2):
        forwarder.set_joint_velocity_target({"slew_hinge_joint": velocity, "boom_prismatic_joint": velocity})
        sim_ctx.step(render=False)

        # Read the cache through the production API, without manually refreshing it.
        values = signals.get_output_dict(*output_names)
        expected = {
            "slew_angle": slew.getAngle(),
            "slew_vel": slew.getCurrentSpeed(),
            "boom_cylinder_pos": boom.getAngle(),
            "boom_cylinder_vel": boom.getCurrentSpeed(),
        }
        assert values == pytest.approx(expected, rel=0, abs=1e-9)
        if previous_values is not None:
            for name in output_names:
                assert values[name] != pytest.approx(previous_values[name], rel=0, abs=1e-6), name
        previous_values = values


def test_openplx_engine_torque_range_reaches_agx_actuator(forwarder: Forwarder895, sim_ctx: SimulationContext):
    engine_name = get_agx_name(forwarder.openplx_result, "drive_train.engine")
    engine = sim_ctx.sim.getConstraint(engine_name)
    assert engine is not None

    for lower, upper in ((-12.5, 34.5), (5.0, 81.0)):
        forwarder.engine_control.set_engine_torque_range(lower, upper)

        # Signals.send() flushes immediately. Check before the engine's pre-step
        # listener computes another range from its speed controller.
        torque_range = engine.getForceRange()
        assert torque_range.lower() == pytest.approx(lower)
        assert torque_range.upper() == pytest.approx(upper)

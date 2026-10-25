"""SimulationContext owns configuration of AGX's process-wide thread count."""

from typing import cast

import agx
import pytest

from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.sim.simulation_cfg import SimulationCfg


@pytest.fixture(autouse=True)
def restore_thread_count():
    original = agx.getNumThreads()
    try:
        yield
    finally:
        agx.setNumThreads(original)


def test_simulation_sets_explicit_thread_count():
    agx.setNumThreads(1)
    context = SimulationContext(SimulationCfg(headless=True, render_interval=0, num_threads=2), agx_args=None)
    try:
        assert agx.getNumThreads() == 2
    finally:
        context.close()


def test_simulation_preserves_current_thread_count_with_none():
    agx.setNumThreads(2)
    context = SimulationContext(SimulationCfg(headless=True, render_interval=0), agx_args=None)
    try:
        assert agx.getNumThreads() == 2
    finally:
        context.close()


@pytest.mark.parametrize("value", [0, -1, True, False, 1.5, "2"])
def test_simulation_rejects_invalid_thread_count(value):
    original = agx.getNumThreads()
    with pytest.raises(ValueError, match="num_threads must be a positive integer or None"):
        SimulationContext(SimulationCfg(headless=True, render_interval=0, num_threads=cast(int, value)), agx_args=None)
    assert agx.getNumThreads() == original
    assert SimulationContext._singleton is None

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pytest

try:
    import agxSDK
    import agxcave.agxenvs.sim.simulation_context as simulation_context_module
    from agxcave.agxenvs.sim import SimulationContext
except Exception:
    pytest.skip(
        "AGX Dynamics bindings are required to import SimulationContext.",
        allow_module_level=True,
    )


def _start_viewer(monkeypatch):
    init_simulation_calls = []

    class App:
        def init(self, _parser):
            pass

        def setAutoStepping(self, _enabled):
            pass

        def initSimulation(self, simulation, initialize_graphics):
            init_simulation_calls.append((simulation, initialize_graphics))

        def getSceneRoot(self):
            return "internal-root"

        def getScene(self):
            return "active-scene"

    app = App()
    monkeypatch.setattr(simulation_context_module.agxIO, "ArgumentParser", lambda args: tuple(args))
    monkeypatch.setattr(simulation_context_module.agxOSG, "ExampleApplication", lambda: app)
    monkeypatch.setattr(simulation_context_module.agx, "HighAccuracyTimer", lambda enabled: enabled)

    context = SimulationContext.__new__(SimulationContext)
    context._sim = cast(agxSDK.Simulation, SimpleNamespace())

    result = context._start_viewer([])

    return context, app, init_simulation_calls, result


def test_start_viewer_initializes_simulation_graphics(monkeypatch):
    context, app, init_simulation_calls, result = _start_viewer(monkeypatch)
    returned_app, timer, _root = result

    assert init_simulation_calls == [(context._sim, True)]
    assert returned_app is app
    assert timer is True


def test_start_viewer_uses_active_scene_group(monkeypatch):
    _context, _app, _init_simulation_calls, result = _start_viewer(monkeypatch)
    _returned_app, _timer, root = result

    assert root == "active-scene"


def test_reset_sim_and_capture_time_without_graphics(sim_ctx):
    assert sim_ctx.app.getVideoServerCapture() is None
    sim_ctx.step()
    assert sim_ctx.sim.getTimeStamp() > 0.0

    sim_ctx.reset_sim_and_capture_time()

    assert sim_ctx.sim.getTimeStamp() == pytest.approx(0.0)
    sim_ctx.step()
    assert sim_ctx.sim.getTimeStamp() == pytest.approx(sim_ctx.dt)

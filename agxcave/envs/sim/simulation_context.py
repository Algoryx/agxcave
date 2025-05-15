
from __future__ import annotations

import sys
from typing import Any, List, Optional, Dict, Tuple

import agx
import agxSDK
import agxOSG
import agxIO

from agxPythonModules.utils.environment import (
    simulation,               # returns the global agxSDK.Simulation
    application,              # returns the (optional) ExampleApplication
    init_app,                 # creates the global app if it doesn’t exist
)

# Gym-style typing aliases (kept minimal on purpose)
ObsType = Any


class SimulationContext:
    """
    Lightweight façade around the AGX *global* simulation.  
    Provides:
      • Physics stepping                                         (`step`)
      • Optional OSG window & manual rendering                    (`render`)
      • A tiny sensor registry so camera-like sensors can refresh (`add_render_sensor`)
    """

    # ------------------------------------------------------------------ #
    # “Enum” for how much we render
    # ------------------------------------------------------------------ #
    class RenderMode:
        HEADLESS = 0        # no window; no OSG draw calls
        PARTIAL  = 1        # OSG window – ONLY when caller asks for it
        FULL     = 2        # window + render every physics step (rarely used)

    # ------------------------------------------------------------------ #
    # construction
    # ------------------------------------------------------------------ #
    def __init__(
        self,
        dt: float = 1 / 120,
        render_mode: int = RenderMode.PARTIAL,
        headless: bool = True,
    ):
        # 1) boot AGX / ExampleApplication -------------------------------------------------
        if application() is None:      # not yet initialised in this process
            init_app()                 # creates the global OSG<->AGX bridge

        self._sim: agxSDK.Simulation = simulation()     # global singleton
        self._sim.setTimeStep(dt)
        self._dt: float   = dt
        self._device: str = "cpu"      # AGX is always CPU

        # 2) optional graphics -------------------------------------------------------------
        self._app: agxOSG.ExampleApplication | None = None
        self._timer: agx.HighAccuracyTimer | None  = None
        self._render_mode = render_mode
        self._headless    = headless

        if render_mode != self.RenderMode.HEADLESS:
            self._app   = agxOSG.ExampleApplication()
            argv = [sys.executable, "--targetFPS", "-1"]
            if headless:
                argv += ["--osgWindow", "0"]
            self._app.init(agxIO.ArgumentParser(argv))
            self._app.setAutoStepping(False)
            self._timer = agx.HighAccuracyTimer(True)

            # IMPORTANT: ExampleApplication resets the timestep; restore it
            old_dt = self._sim.getTimeStep()
            self._app.initSimulation(self._sim, True)
            self._sim.setTimeStep(old_dt)

        # 3) global solver flags -----------------------------------------------------------
        solver = self._sim.getSolver()
        solver.setUseParallelPgs(True)
        solver.setUse32bitGranularBodySolver(True)
        solver.setUseGranularWarmStarting(True)
        solver.setNumPPGSRestingIterations(10)

        # 4) sensor registry ---------------------------------------------------------------
        self._sensors: List[Any] = []

    # ------------------------------------------------------------------ #
    # public API (Isaac-style conveniences)
    # ------------------------------------------------------------------ #
    @property
    def sim(self) -> agxSDK.Simulation:
        """Direct access to the underlying AGX simulation."""
        return self._sim

    @property
    def dt(self) -> float:
        return self._dt

    @property
    def device(self) -> str:
        return self._device

    # ------------------------------------------------------------------ #
    # rendering helpers
    # ------------------------------------------------------------------ #
    def add_render_sensor(self, sensor) -> None:
        """Register a sensor whose *image* must be updated each render call."""
        self._sensors.append(sensor)

    def render_every(self, sim_step: int, every_k: int) -> bool:
        """Utility for envs:  call `render` when this returns *True*."""
        return (
            self._app is not None
            and self._render_mode >= self.RenderMode.PARTIAL
            and (sim_step % every_k == 0)
        )

    def render(self) -> None:
        """Do *one* OSG draw call (if a window exists)."""
        if self._app is None or self._timer is None:
            return
        self._app.executeOneStepWithGraphics(self._timer)

    # ------------------------------------------------------------------ #
    # stepping & reset
    # ------------------------------------------------------------------ #
    def step(self, *, render: bool = False) -> None:
        """Advance physics by one step and optionally refresh the window."""
        self._sim.stepForward()

        # update any registered sensors
        for sensor in self._sensors:
            sensor.update(self._dt, force_recompute=render)

        if render:
            self.render()

    # simple, full-simulation reset; specialised envs can do finer resets
    def reset(self) -> None:
        self._sim.cleanup(
            agxSDK.Simulation.SYSTEM
            | agxSDK.Simulation.SPACE
            | agxSDK.Simulation.MATERIALS
            | agxSDK.Simulation.ASSEMBLIES
            | agxSDK.Simulation.PARTICLE_SYSTEMS
            | agxSDK.Simulation.CONTACT_DATA,
            False,
        )

    # ------------------------------------------------------------------ #
    # shutdown
    # ------------------------------------------------------------------ #
    def close(self) -> None:
        """Release OSG window and clear sensor list."""
        if self._app is not None:
            self._app = None
        self._sensors.clear()
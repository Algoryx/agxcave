# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from __future__ import annotations

import sys
import logging
from typing import TYPE_CHECKING

import agx, agxSDK, agxIO, agxOSG, agxPython
from agxPythonModules.utils.environment import create_or_set_script_context
from agxPythonModules.agxGym.utils import  DisplayVirtualCameraGUI, ExitException


if TYPE_CHECKING:
    from .simulation_cfg import SimulationCfg

log = logging.getLogger(__name__)


class SimulationContext:
    _singleton: "SimulationContext | None" = None          # global handle

    class RenderMode:
        HEADLESS = 0          # no window, no draw calls
        PARTIAL  = 1          # window; user decides when to render
        FULL     = 2          # window; render every physics step

    # ------------------------------------------------------------------
    @staticmethod
    def instance() -> "SimulationContext | None":
        """Return the current SimulationContext (or *None*)."""
        return SimulationContext._singleton

    def __new__(cls, *a, **kw):
        if SimulationContext._singleton is not None:
            raise ExitException("A SimulationContext already exists "
                                "in this process.")
        return super().__new__(cls)

    # ------------------------------------------------------------------
    def __init__(self, cfg:SimulationCfg, **kwargs):
        # --- AGX global initialisation --------------------------------
        self.init = agx.AutoInit() # keep the AutoInit object alive for the whole lifetime

        # --- core simulation ------------------------------------------
        self._sim = agxSDK.Simulation()
        self._sim.setTimeStep(cfg.dt)
        self._dt  = cfg.dt

        # --- viewer ---------------------------------------------------
        self._app   : agxOSG.ExampleApplication | None = None
        self._timer : agx.HighAccuracyTimer    | None  = None
        self._mode      = cfg.render_mode
        self._headless  = cfg.headless
        if self._mode != SimulationContext.RenderMode.HEADLESS:
            self._start_viewer()

        # register singleton *after* full init succeeds
        SimulationContext._singleton = self

    # ------------------------------------------------------------------
    def _start_viewer(self):
        """Create the OSG window and bind it to the simulation."""
        self._app = agxOSG.ExampleApplication()
        argv = [sys.executable, "--targetFPS", "-1"]
        if self._headless:
            argv += ["--osgWindow", "0"]
        self._app.init(agxIO.ArgumentParser(argv))
        self._app.setAutoStepping(False)

        old_dt = self._sim.getTimeStep()
        # initSimulation(sim, **True**) told AGX to look for buildScene()
        self._app.initSimulation(self._sim, False)
        self._sim.setTimeStep(old_dt)
        self._timer = agx.HighAccuracyTimer(True)

        # one-liner that lets AGX sensors find the current script context
        create_or_set_script_context(self._sim,
                                     self._app,
                                     self._app.getSceneRoot())

    # ---------------- public helpers ----------------------------------
    @property
    def sim(self):     
        return self._sim
    
    @property
    def dt(self):      
        return self._dt
    
    @property
    def root(self):    # OSG scene-graph root (valid even headless)
        return self._app.getSceneRoot() if self._app else agxOSG.Group()
    
    @property
    def app(self):
        return self._app

    def has_gui(self): 
        return self._app is not None

    # ------------------------------------------------------------------
    def step(self, render: bool = False):
        self._sim.stepForward()
        if render and self._app and self._timer:
            self._app.executeOneStepWithGraphics(self._timer)

    # ------------------------------------------------------------------
    def reset(self):
        """Soft reset – keep window, erase simulation state."""
        self._sim.cleanup(agxSDK.Simulation.CLEANUP_ALL, False)
        if self._app:
            # initSimulation(..., True) uploads all existing
            # scene-graph nodes (including each RenderToImage’s FBO) to the OpenGL
            # context.
            self._app.initSimulation(self._sim, True)

    # ------------------------------------------------------------------
    def close(self):
        """Hard shutdown.  After this you may create another context."""
        if self._app:
            self._app = None
        self._sim.cleanup(agxSDK.Simulation.SYSTEM, False)
        SimulationContext._singleton = None
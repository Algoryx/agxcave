# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from __future__ import annotations

import sys
import logging
from typing import TYPE_CHECKING, List

import agx
import agxSDK
import agxIO
import agxOSG
from agxPythonModules.utils.environment import create_or_set_script_context
from agxPythonModules.agxGym.utils import ExitException


if TYPE_CHECKING:
    from .simulation_cfg import SimulationCfg

log = logging.getLogger(__name__)


class SimulationContext:
    _singleton: SimulationContext | None = None  # global handle

    class RenderMode:
        HEADLESS = 0  # no window, no draw calls
        PARTIAL = 1  # window; user decides when to render
        FULL = 2  # window; render every physics step

    # ------------------------------------------------------------------
    @staticmethod
    def instance() -> "SimulationContext | None":
        """Return the current SimulationContext (or *None*)."""
        return SimulationContext._singleton

    def __new__(cls, *a, **kw):
        if SimulationContext._singleton is not None:
            raise ExitException("A SimulationContext already exists " "in this process.")
        return super().__new__(cls)

    # ------------------------------------------------------------------
    def __init__(
        self, cfg: SimulationCfg, render_mode: str | None, agx_args: List[str] | None, **kwargs
    ):
        # --- AGX global initialisation --------------------------------
        self.init = agx.AutoInit()  # keep the AutoInit object alive for the whole lifetime

        # --- core simulation ------------------------------------------
        self._sim = agxSDK.Simulation()
        self._sim.setTimeStep(cfg.dt)
        self._dt = cfg.dt

        # 3) Decide: headless vs. viewer
        #    if render_mode == "human", use FULL; else HEADLESS:
        if render_mode == "human":
            # self._mode = SimulationContext.RenderMode.FULL
            self._headless = False
        else:
            # either "rgb_array" or None → only create a window if headless==False but
            # render_mode!=None?
            # Here, we’ll treat any non‐"human" as HEADLESS or PARTIAL.
            # self._mode = SimulationContext.RenderMode.PARTIAL
            self._headless = cfg.headless

        # --- viewer ---------------------------------------------------
        self._app: agxOSG.ExampleApplication
        self._root: agxOSG.osg.Group
        self._timer: agx.HighAccuracyTimer

        self._app, self._timer, self._root = self._start_viewer(agx_args)
        # one-liner that lets AGX sensors find the current script context
        create_or_set_script_context(self._sim, self._app, self._root)

        # register singleton *after* full init succeeds
        SimulationContext._singleton = self

    # ------------------------------------------------------------------
    def _start_viewer(
        self, agx_args: List[str] | None = None
    ) -> tuple[agxOSG.ExampleApplication, agx.HighAccuracyTimer, agxOSG.osg.Group]:
        """Create the OSG window and bind it to the simulation."""
        argv = [sys.executable, "--targetFPS", "-1"]
        if self._headless:
            argv += ["--osgWindow", "0"]

        final_argv = list(argv) + list(agx_args or [])

        parser = agxIO.ArgumentParser(final_argv)
        app = agxOSG.ExampleApplication()
        app.init(parser)
        app.setAutoStepping(False)

        old_dt = self._sim.getTimeStep()
        # initSimulation(sim, **True**) told AGX to look for buildScene()
        app.initSimulation(self._sim, False)
        timer = agx.HighAccuracyTimer(True)
        self._sim.setTimeStep(old_dt)

        return app, timer, app.getSceneRoot()

    # ---------------- public helpers ----------------------------------
    @property
    def sim(self):
        return self._sim

    @property
    def dt(self):
        return self._dt

    @property
    def root(self):  # OSG scene-graph root (valid even headless)
        return self._root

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
        """
        Soft reset of the AGX simulation:
        - Remove all existing simulation elements (bodies, constraints, materials, etc.)
        - Re-initialize the ExampleApplication (OSG) so that visuals are rebuilt
        """

        # If an OSG ExampleApplication exists, re‐initialize it so that new simulation
        # state is correctly mapped to graphical nodes
        if self._app:
            old_dt = self._sim.getTimeStep()
            self._app.initSimulation(
                self._sim, True
            )  # True → recreate all visual nodes :contentReference[oaicite:13]{index=13}
            self._sim.setTimeStep(old_dt)

        self._sim.stepForward()

    # ------------------------------------------------------------------
    def close(self):
        """Hard shutdown.  After this you may create another context."""
        if self._app:
            # Properly shutdown AGX application and close GUI windows
            try:
                if hasattr(self._app, "shutdown"):
                    self._app.shutdown()
                elif hasattr(self._app, "cleanup"):
                    self._app.cleanup()
            except Exception as e:
                print(f"Warning: Error during app shutdown: {e}")
            self._app = None
        self._sim.cleanup(agxSDK.Simulation.SYSTEM, False)
        SimulationContext._singleton = None
        del self._sim
        self._sim = None
        del self.init
        self.init = None
        self.closed = True

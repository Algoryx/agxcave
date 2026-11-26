from __future__ import annotations

import sys
import logging
from typing import TYPE_CHECKING, List

import agx
import agxSDK
import agxIO
import agxOSG
from agxPythonModules.utils.environment import create_or_set_script_context


if TYPE_CHECKING:
    from .simulation_cfg import SimulationCfg

log = logging.getLogger(__name__)


class ExitException(Exception):
    def __init__(self, msg):
        super().__init__(msg)


class SimulationContext:
    """
    Thin wrapper that owns an AGX `Simulation` and (optionally) an OSG viewer.

    Singleton by design: AGX/viewer/script context is effectively
    process-global, so multiple concurrent SimulationContexts in one Python
    process are not supported.
    """

    _singleton: SimulationContext | None = None

    def __init__(
        self,
        cfg: SimulationCfg,
        agx_args: List[str] | None,
        **kwargs,
    ):
        """
        Create and own an AGX Dynamics simulation, and optionally an OSG viewer.
        """
        # Make sure object is singleton
        if type(self)._singleton is not None:
            raise ExitException(
                "A SimulationContext already exists in this process. Close it before creating a new one."
            )

        cfg.validate()
        self._external_agx_env = False
        self._render_interval = cfg.render_interval

        agx.setNumThreads(cfg.num_threads)

        # Create the simulation
        self._sim = agxSDK.Simulation()

        # Setup arguments for headless
        argv = [sys.executable, "--targetFPS", "-1"]

        # Supress window creation
        if cfg.headless and cfg.render_interval > 0:
            argv += ["--osgWindow", "0"]
        # With render_interval 0 we have no use of graphics context
        if cfg.headless and cfg.render_interval == 0:
            argv += ["-a"]

        # Combine input-args, allowing override
        agx_args = list(argv) + list(agx_args or [])

        _app, self._timer, self._root = self._start_viewer(agx_args)
        self._app: agxOSG.ExampleApplication = _app

        # Set timestep
        # (placed after creation of timer, but I'm not sure if this is needed)
        self._sim.setTimeStep(cfg.dt)
        self._dt = cfg.dt

        # Set up the Python script context so agxPython.getContext() works in
        # callbacks or utilities. Without this, context-dependent calls
        # (e.g. environment.getSceneRoot()) may fail.
        create_or_set_script_context(self._sim, self._app, self._root)

        # register singleton *after* full init succeeds
        SimulationContext._singleton = self

    # ------------------------------------------------------------------
    @classmethod
    def create_from_agx_env(
        cls,
        sim: agxSDK.Simulation,
        app: agxOSG.ExampleApplication,
        root=None,
        timer: agx.HighAccuracyTimer | None = None,
        *,
        render_interval: int = 1,
    ) -> "SimulationContext":
        """
        Wrap an already-running AGX environment instead of creating a new one.

        For callers that bootstrap AGX themselves (pytest fixtures,
        `agxPythonModules.utils.environment.init_app`-driven scripts) and only
        need the `sim`/`app`/`root`/`step()` surface for `InteractiveScene`,
        not ownership of AGX creation or teardown. Unlike the constructor,
        this does not register the process singleton and does not touch
        `app.setAutoStepping(...)` — callers may already be running under
        autostepping (e.g. `app.run()`), and forcing it off here would stop
        their simulation from advancing. `close()` must not be called on the
        result. Rendering defaults to an interval of one for an external AGX
        application; pass ``render_interval=0`` to skip scene viewer creation.
        """
        ctx = cls.__new__(cls)
        ctx._sim = sim
        ctx._app = app
        ctx._root = root
        ctx._timer = timer if timer is not None else agx.HighAccuracyTimer(True)
        ctx._dt = sim.getTimeStep()
        ctx._external_agx_env = True
        ctx._render_interval = render_interval
        return ctx

    # ------------------------------------------------------------------
    def _start_viewer(
        self,
        agx_args: List[str],
    ) -> tuple[agxOSG.ExampleApplication, agx.HighAccuracyTimer, agxOSG.osg.Group]:
        """Create the OSG window and bind it to the simulation."""
        parser = agxIO.ArgumentParser(agx_args)
        # Create an 'application'. Handles windows
        app = agxOSG.ExampleApplication()
        # 'Initialize' the application
        app.init(parser)
        # Turn off autostepping to enable manual control.
        # (Otherwise app.executeOneStepWithGraphics steps simulation.)
        app.setAutoStepping(False)
        # Connect the simulation to the application
        # (without this, the simulation runs without osg/rendering)
        app.initSimulation(self._sim, True)
        # Create a high-accuracy timer (passed to rendering step for frame timing)
        timer = agx.HighAccuracyTimer(True)

        # Return the scene group that agxViewer gives scripts, not AGX internal getSceneRoot()
        return app, timer, app.getScene()

    @property
    def sim(self) -> agxSDK.Simulation:
        if self._sim is None:
            raise RuntimeError("Simulation Context has been closed")
        return self._sim

    @property
    def render_interval(self) -> int:
        """Simulation steps between rendered frames; zero disables rendering."""
        return self._render_interval

    @property
    def dt(self):
        return self._dt

    @property
    def root(self):
        return self._root

    @property
    def app(self):
        return self._app

    def reset_sim_and_capture_time(self) -> None:
        """Rewind simulation time and its video capture schedule together."""
        self.sim.setTimeStamp(0.0)
        capture = self._app.getVideoServerCapture()
        if capture is not None and capture.getEnableSyncWithSimulation():
            # Capture must not wait for the previous episode's timestamp; it should resume immediately.
            capture.resetTime()

    def step(self, render: bool = False):
        assert self._sim is not None, "step() was called after close()"
        assert self._app is not None, "step() was called after close()"
        assert self._timer is not None, "step() was called after close()"

        self._sim.stepForward()
        if render:
            # Does not step simulation, as autostepping is off.
            # even if is sounds as if it will, by the name.
            self._app.executeOneStepWithGraphics(self._timer)
        else:
            self._app.executeOneStepWithoutGraphics()

    def render(self) -> None:
        """Process graphics and viewer events without advancing simulation time."""
        if self._app is not None and self._timer is not None and self._render_interval > 0:
            auto_stepping = self._app.getAutoStepping()
            if auto_stepping:
                self._app.setAutoStepping(False, False)
            try:
                self._app.executeOneStepWithGraphics(self._timer)
            finally:
                if auto_stepping:
                    self._app.setAutoStepping(True, False)

    def close(self):
        assert self._sim is not None, "close was called twice"
        if self._external_agx_env:
            raise RuntimeError(
                "Cannot close a SimulationContext created via create_from_agx_env(); it does not own the AGX process."
            )

        # Drop viewer references first
        self._app = None  # type: ignore - Should not affect _app type
        self._timer = None
        self._root = None

        # Tear down sim (consider CLEANUP_ALL if you want a full teardown)
        # if available in your build
        self._sim.cleanup(agxSDK.Simulation.CLEANUP_ALL, False)
        self._sim = None

        type(self)._singleton = None

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, List

import agx
import agxSDK
import agxRender
from agxPythonModules.agxRender.environment import create_or_set_script_context


if TYPE_CHECKING:
    from agxcave.agxenvs.ui.viewer import Viewer

    from .simulation_cfg import SimulationCfg

log = logging.getLogger(__name__)


class ExitException(Exception):
    def __init__(self, msg):
        super().__init__(msg)


class SimulationContext:
    """
    Thin wrapper that owns an AGX `Simulation` and an optional agxRender application.

    Singleton by design: AGX/rendering/script context is effectively
    process-global, so multiple concurrent SimulationContexts in one Python
    process are not supported.
    """

    _singleton: SimulationContext | None = None

    def __init__(
        self,
        cfg: SimulationCfg,
        agx_args: List[str] | None,
        **kwargs,
    ) -> None:
        """
        Create and own an AGX Dynamics simulation and an optional agxRender application.
        """
        # Make sure object is singleton
        if SimulationContext._singleton is not None:
            raise ExitException(
                "A SimulationContext already exists in this process. Close it before creating a new one."
            )

        cfg.validate()
        self._cfg = cfg
        self._external_agx_env = False
        self._render_interval = cfg.render_interval
        agx.setNumThreads(cfg.num_threads)

        # Create the simulation
        self._sim = agxSDK.Simulation()

        self._app = self._start_renderer(list(agx_args or [])) if cfg.render_interval > 0 else None

        # Set timestep
        # (placed after creation of timer, but I'm not sure if this is needed)
        self._sim.setTimeStep(cfg.dt)
        self._dt = cfg.dt

        # Set up the Python script context so agxPython.getContext() works in
        # callbacks or utilities. Without this, context-dependent calls
        # (e.g. environment.getSceneRoot()) may fail.
        create_or_set_script_context(self._sim)

        # register singleton *after* full init succeeds
        SimulationContext._singleton = self

    @classmethod
    def is_rendering_enabled(cls) -> bool:
        """Return whether rendering is enabled in the active context.

        Without an active context, assume rendering is enabled.
        """
        return cls._singleton is None or cls._singleton.render_interval > 0

    # ------------------------------------------------------------------
    @classmethod
    def create_from_agx_env(
        cls,
        sim: agxSDK.Simulation,
        app: agxRender.Application | None = None,
        root=None,
        timer=None,
        *,
        render_interval: int = 1,
    ) -> "SimulationContext":
        """
        Wrap an already-running AGX environment instead of creating a new one.

        For callers that bootstrap AGX themselves (pytest fixtures,
        `agxPythonModules.utils.environment.init_app`-driven scripts) and only
        need the `sim`/`app`/`step()` surface for `InteractiveScene`,
        not ownership of AGX creation or teardown. Unlike the constructor,
        this does not register the process singleton and does not touch
        `app.setAutoStepping(...)` — callers may already be running under
        autostepping (e.g. `app.run()`), and forcing it off here would stop
        their simulation from advancing. `close()` must not be called on the
        result. Rendering defaults to an interval of one for an external AGX
        application; pass ``render_interval=0`` to skip scene viewer creation.
        """
        ctx = cls.__new__(cls)
        del root, timer  # Legacy agxOSG values retained only for call compatibility.
        ctx._sim = sim
        ctx._app = app
        ctx._dt = sim.getTimeStep()
        ctx._external_agx_env = True
        ctx._render_interval = render_interval
        return ctx

    # ------------------------------------------------------------------
    def _start_renderer(
        self,
        agx_args: List[str],
    ) -> agxRender.Application:
        """Create an explicit agxRender session bound to the simulation."""
        app = agxRender.Application()
        if not app.parseArgumentList(agx_args):
            raise RuntimeError("agxRender.Application.parseArgumentList failed")
        app.options().simulation = self._sim
        app.options().headless = self._render_interval > 0 and self._cfg.headless
        app.setAutoStepping(False)
        if not app.beginSession():
            raise RuntimeError("agxRender.Application.beginSession failed")
        return app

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
    def dt(self) -> float:
        return self._dt

    # TODO: Should this be removed since it just returns None?
    @property
    def root(self) -> None:
        return None

    @property
    def app(self) -> agxRender.Application | None:
        return self._app

    def reset_sim_and_capture_time(self) -> None:
        """Rewind simulation time and its video capture schedule together."""
        self.sim.setTimeStamp(0.0)

    def step(self, render: bool = False, *, viewer: Viewer | None = None) -> None:
        """Advance physics once and optionally render with the caller's viewer."""
        assert self._sim is not None, "step() was called after close()"
        self._sim.stepForward()
        if render:
            self.render(viewer=viewer)

    def render(self, viewer: Viewer | None = None) -> None:
        """Process graphics and viewer events without advancing simulation time."""
        app = self._app
        if app is None or self._render_interval <= 0:
            return

        if viewer is not None:
            viewer.prepare_render()
        auto_stepping = app.getAutoStepping()
        if auto_stepping:
            app.setAutoStepping(False)
        try:
            if not app.stepFrame():
                raise ExitException("agxRender viewer session ended")
        finally:
            if auto_stepping:
                app.setAutoStepping(True)

    def close(self) -> None:
        assert self._sim is not None, "close was called twice"
        if self._external_agx_env:
            raise RuntimeError(
                "Cannot close a SimulationContext created via create_from_agx_env(); it does not own the AGX process."
            )

        if self._app is not None:
            self._app.endSession()
            self._app = None

        # Imported visuals are registered globally even without a viewer session.
        # Release their geometry and mesh references before destroying the sim.
        agxRender.clearScene()

        self._sim.cleanup(agxSDK.Simulation.CLEANUP_ALL, False)
        self._sim = None
        SimulationContext._singleton = None

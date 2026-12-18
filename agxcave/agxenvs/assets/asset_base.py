from __future__ import annotations

from typing import TYPE_CHECKING
from abc import ABC, abstractmethod

import agx
from agxPythonModules.agxRender.environment import simulation
from agxcave.agxenvs.relaxation import ResetRelaxationStatus
from agxcave.agxenvs.sim.simulation_context import SimulationContext

if TYPE_CHECKING:
    import agxSensor

    from .asset_cfg import AssetBaseCfg


class AssetBase(ABC):
    """
    Base class for any mesh- or articulation-based asset.
    """

    def __init__(self, cfg: AssetBaseCfg):
        self.sim = simulation()
        self.cfg = cfg
        # in actual code you'd defer initialize until the mesh stage,
        # but here we just call the stub immediately:
        self._is_initializing = True
        try:
            self._initialize_impl()
        finally:
            self._is_initializing = False
        if SimulationContext.is_rendering_enabled():
            self._create_visual()

    @abstractmethod
    def _initialize_impl(self):
        """
        Subclasses override this to:
          - load meshes
          - create colliders
          - set materials
          - spawn RigidBody/Articulation
        """
        raise NotImplementedError("Must implement in subclass")

    @abstractmethod
    def _create_visual(self):
        raise NotImplementedError("Must implement in subclass")

    @abstractmethod
    def add_to_sensor_environment(self, environment: agxSensor.Environment) -> None:
        """Add the asset's collision geometries to the given sensor environment."""
        raise NotImplementedError("Must implement in subclass")

    def _get_spawn_transform(self):
        """Build an AffineMatrix4x4 from cfg.init_state."""
        pos = agx.Vec3(*self.cfg.init_state.pos)
        # AGX Quat expects (x,y,z,w)
        rot = agx.Quat(
            self.cfg.init_state.rot[0],
            self.cfg.init_state.rot[1],
            self.cfg.init_state.rot[2],
            self.cfg.init_state.rot[3],
        )
        return agx.AffineMatrix4x4(rot, pos)

    @abstractmethod
    def reset(self):
        """Reset this asset"""

    def prepare_reset_relaxation(self) -> None:
        """
         Prepare this asset for scene-owned reset relaxation.

        Optional to implement for subclass even if participating in reset relaxation
        """
        pass

    def reset_relaxation_status(self) -> ResetRelaxationStatus:
        """
        Report whether this asset has settled during reset relaxation.

        Must be implemented by subclass if participating in reset relaxation
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement reset_relaxation_status when participating in reset relaxation."
        )

    def finalize_reset_relaxation(self) -> None:
        """Finalize this asset after scene-owned reset relaxation.

        Optional to implement for subclass even if participating in reset relaxation
        """
        pass

    def close(self) -> None:
        """Release resources that are not automatically garbage collected, e.g. AGX StepEventListeners."""
        pass

    @abstractmethod
    def get_material(self, name: str) -> agx.Material:
        raise NotImplementedError("Must implement in subclass")

    def on_simulation_time_changed(self, time_shift: float) -> None:
        """Handle a clock change outside physics stepping, in seconds.

        `time_shift` is defined as new time minus old time.
        """

from __future__ import annotations

from typing import TYPE_CHECKING
from abc import ABC, abstractmethod

import agx
from agxPythonModules.utils.environment import simulation
from agxcave.agxenvs.reset_relaxation import ResetRelaxationStatus

if TYPE_CHECKING:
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
        self._create_visual()

    def _initialize_impl(self):
        """
        Subclasses override this to:
          - load meshes
          - create colliders
          - set materials
          - spawn RigidBody/Articulation
        """
        raise NotImplementedError("Must implement in subclass")

    def _create_visual(self):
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

    def prepare_reset_relaxation(self) -> None:
        """Prepare this asset for scene-owned reset relaxation."""

    def reset_relaxation_status(self) -> ResetRelaxationStatus:
        """Report whether this asset has settled during reset relaxation."""
        raise NotImplementedError(f"{type(self).__name__} does not implement reset relaxation status.")

    def finalize_reset_relaxation(self) -> None:
        """Finalize this asset after scene-owned reset relaxation."""

    @abstractmethod
    def get_material(self, ref: str | None = None) -> agx.Material:
        raise NotImplementedError("Must implement in subclass")

# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab
from __future__ import annotations

from typing import  TYPE_CHECKING

import agx

if TYPE_CHECKING:
    from .asset_cfg import AssetBaseCfg

class AssetBase:
    """
    Base class for any mesh- or articulation-based asset.
    """

    def __init__(self, cfg: AssetBaseCfg):
        self.cfg = cfg
        # TODO: Remove
        self._body: agx.RigidBody = None
        # in actual code you'd defer initialize until the mesh stage,
        # but here we just call the stub immediately:
        self._initialize_impl()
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
        # AGX Quat expects (w,x,y,z)
        rot = agx.Quat(self.cfg.init_state.rot[0],
                       self.cfg.init_state.rot[1],
                       self.cfg.init_state.rot[2],
                       self.cfg.init_state.rot[3])
        return agx.AffineMatrix4x4(rot, pos)

    def get_material(self, ref: str | None = None) -> agx.Material:
        raise NotImplementedError("Must implement in subclass")

    @property
    def body(self) -> agx.RigidBody:
        """Return the underlying AGX body (RigidBody or Articulation)."""
        return self._body

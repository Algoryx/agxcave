from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import agx
import agxSDK
from agxPythonModules.utils.environment import simulation

from agxcave.agxenvs.assets.asset_base import AssetBase

if TYPE_CHECKING:
    from .rigid_body_collection_cfg import RigidBodyCollectionCfg
    from .rigid_body import RigidBody
    from .rigid_body_cfg import RigidBodyCfg

logger = logging.getLogger(__name__)


class RigidBodyCollection(AssetBase):
    """Collection of rigid bodies spawned as a single asset."""

    def __init__(self, cfg: RigidBodyCollectionCfg):
        self.assets: dict[str, RigidBody] = {}
        self.bodies: dict[str, agx.RigidBody] = {}
        self._assembly = agxSDK.Assembly()
        super().__init__(cfg)

    def _initialize_impl(self) -> None:
        self.assets = {}
        self.bodies = {}

        # Derived collections may populate ``cfg.rigid_bodies`` before calling
        # this method. Each entry is the concrete configuration for one body.
        for name, body_cfg in self.cfg.rigid_bodies.items():
            cfg = body_cfg.copy()
            if cfg.name is None:
                cfg.name = name
            asset = self._create_asset(cfg)
            self.assets[name] = asset
            self.bodies[name] = asset.body
            self._assembly.add(asset.body)

        simulation().add(self._assembly)
        # TODO Remove
        self._body = None

    def _create_asset(self, cfg: "RigidBodyCfg") -> "RigidBody":
        """Create one body asset from its configuration."""
        return cfg.class_type(cfg)

    def _create_visual(self) -> None:
        # Visuals are created by each rigid body asset itself.
        pass

    def get_material(self, name: str) -> agx.Material:
        for asset in self.assets.values():
            try:
                return asset.get_material(name)
            except KeyError:
                pass

        raise KeyError(name)

    def reset(self) -> None:
        for asset in self.assets.values():
            reset_fn = getattr(asset, "reset", None)
            if callable(reset_fn):
                reset_fn()
        self._assembly.setPosition(agx.Vec3(*self.cfg.init_state.pos))
        self._assembly.setRotation(agx.Quat(*self.cfg.init_state.rot))

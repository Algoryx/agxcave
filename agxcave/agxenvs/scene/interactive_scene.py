# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from __future__ import annotations

import agxRender
from dataclasses import fields, MISSING

from agxcave.agxenvs.ui import Viewer
from agxcave.agxenvs.assets.asset_cfg import AssetBaseCfg
from agxcave.agxenvs.sensors import SensorCfg
from agxcave.agxenvs.terrains         import TerrainGeneratorCfg, TerrainGenerator
from agxcave.agxenvs.utils.string import resolve_matching_names
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agxcave.agxenvs.scene import InteractiveSceneCfg


class InteractiveScene:
    def __init__(self, cfg: InteractiveSceneCfg, sim=None, app = None, root=None):
        """Initializes the scene with the provided configuration."""
        
        print("[DEBUG] Initializing Push scene...")

        self.sim =  sim # Global AGX simulation
        self.app = app
        self.root = root 
        self.cfg = cfg
        self._build_scene()

    def _build_scene(self):
        """Parse cfg and build the whole simulation."""
        self.viewer  = Viewer(self.cfg.viewer, sim=self.sim, app=self.app)
        # Generic containers (you can specialise later if you wish)
        self.assets   = {}
        self.sensors  = {}
        self.terrain  = None

        self._add_entities_from_cfg()
        print("Scene assets at creation:", self.assets.keys())


        # finally generate terrain if we have one
        if self.terrain is not None:
            self.terrain.generate()

        print("[DEBUG] Push scene initialization complete.")

    def _add_entities_from_cfg(self):
        """Instantiate everything that appears in cfg."""
        for f in fields(self.cfg):                 # <– hier statt vars(...)
            name  = f.name
            value = getattr(self.cfg, name)

            if value is None or value is MISSING:
                continue

            # -------- terrain -------------------------------------------------
            if isinstance(value, TerrainGeneratorCfg):
                self.terrain = TerrainGenerator(value, self.root, self.sim)
                continue

            # -------- assets --------------------------------------------------
            if isinstance(value, AssetBaseCfg):
                asset_cls = value.class_type        # z. B. GenericRobot
                asset     = asset_cls(value, sim=self.sim)
                self.assets[name] = asset
                continue

            # -------- sensors -------------------------------------------------
            if isinstance(value, SensorCfg):
                sensor_cls = value.class_type
                sensor     = sensor_cls(value, sim=self.sim)
                self.assets[name]  = sensor
                self.sensors[name] = sensor
                continue
    def reset(self):
        """Reset the scene to its initial state."""
        print("[DEBUG] Resetting Push scene...")
        self._build_scene()
        #for asset in self.assets.values():
        #    if hasattr(asset, 'reset'):
        #        asset.reset()
#

    def get_asset(self, name: str):
        """Return any asset by name."""
        return self.assets.get(name, None)

    def getObject(self, name_or_pattern):
        for asset in self.assets.values():
            if hasattr(asset, "joints"):
                names = resolve_matching_names(name_or_pattern, asset.joints)
                if names:
                    return asset.joints[names[0]]
            if hasattr(asset, "bodies"):
                names = resolve_matching_names(name_or_pattern, asset.bodies)
                if names:
                    return asset.bodies[names[0]]
        return None
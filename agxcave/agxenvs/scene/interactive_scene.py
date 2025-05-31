from __future__ import annotations

import agxRender
from dataclasses import fields   # ← add this import at the top

from agxcave.agxenvs.sim.tools import root as default_root
from agxcave.agxenvs.ui import Viewer
from agxcave.agxenvs.assets.asset_cfg import AssetBaseCfg
from agxcave.agxenvs.sensors import SensorCfg
from agxcave.agxenvs.terrains         import TerrainGeneratorCfg, TerrainGenerator
from agxcave.agxenvs.utils.string import resolve_matching_names
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agxcave.agxenvs.scene import InteractiveSceneCfg


class InteractiveScene:
    def __init__(self, cfg: InteractiveSceneCfg, sim=None, app = None):
        """Initializes the scene with the provided configuration."""
        
        print("[DEBUG] Initializing Push scene...")

        self.sim =  sim # Global AGX simulation
        self.app = app
        self.root = default_root() 
        self.cfg = cfg
        self._build_scene()

    def _build_scene(self):
        """Parse cfg and build the whole simulation."""
        self.viewer  = Viewer(self.cfg.viewer, sim=self.sim, app=self.app)

        # Generic containers (you can specialise later if you wish)
        self.assets   = {}
        self.terrain  = None
        self.sensors  = {}

        self._add_entities_from_cfg()

        # finally generate terrain if we have one
        if self.terrain is not None:
            self.terrain.generate()

        print("[DEBUG] Push scene initialization complete.")

    def _add_entities_from_cfg(self):
        """Instantiate everything that appears in cfg."""
        for name, value in self.cfg.__dict__.items():
            if value is None:
                continue

            # -------------------- terrain -----------------------------
            if isinstance(value, TerrainGeneratorCfg):
                self.terrain = TerrainGenerator(value, self.root, self.sim)
                continue

            # --------------------- assets -----------------------------
            if isinstance(value, AssetBaseCfg):
                asset_cls = value.class_type               # e.g. GenericRobot
                asset     = asset_cls(value, sim=self.sim)     # pass the cfg
                self.assets[name] = asset
                continue

                 # --------------------- sensors ----------------------------
            if isinstance(value, SensorCfg):
                sensor_cls = value.class_type           # e.g. CameraSensor
                sensor     = sensor_cls(value, sim=self.sim)
                self.assets[name]  = sensor             # store exactly like other assets
                self.sensors[name] = sensor             # optional: keep a dedicated dict
                continue

    def reset(self):
        """Reset the scene to its initial state."""
        print("[DEBUG] Resetting Push scene...")
        for asset in self.assets.values():
            if hasattr(asset, 'reset'):
                asset.reset()

    def update(self, dt: float):
        """Update all assets in the scene."""
        print(f"[DEBUG] Updating Push scene with dt={dt}...")
        for asset in self.assets.values():
            if hasattr(asset, 'update'):
                asset.update(dt)

    def get_asset(self, name: str):
        """Return any asset by name."""
        return self.assets.get(name, None)

    def update(self, dt: float):
        """Update the scene."""
        
        #print(f"[DEBUG] Updating scene with dt={dt}")
        # Update simulation (step simulation forward, etc.)
        pass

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
# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from __future__ import annotations

from typing import Dict, Any, Type, TYPE_CHECKING
from dataclasses import fields, MISSING
import logging

from agxcave.agxenvs.ui import Viewer
from agxcave.agxenvs.assets.asset_cfg import AssetBaseCfg
from agxcave.agxenvs.assets.asset_base import AssetBase
from agxcave.agxenvs.sensors import SensorCfg, Sensor
from agxcave.agxenvs.terrains         import TerrainGeneratorCfg, TerrainGenerator
from agxcave.agxenvs.utils.string import resolve_matching_names

if TYPE_CHECKING:
    from agxcave.agxenvs.scene import InteractiveSceneCfg


logger = logging.getLogger(__name__)


class InteractiveScene:
    def __init__(self,
                 cfg: InteractiveSceneCfg,
                 sim=None,
                 app = None,
                 root=None) -> None:
        """Initializes the scene with the provided configuration."""

        self.sim =  sim # Global AGX simulation
        self.app = app
        self.root = root
        self.cfg: InteractiveSceneCfg = cfg

        self.viewer: Viewer | None = None
        self.assets: Dict[str, AssetBase | Sensor] = {}
        self.sensors: Dict[str, Sensor] = {}
        self.terrain: TerrainGenerator | None = None

        logger.debug("Initializing InteractiveScene...")
        self._build_scene()

    def _build_scene(self):
        """Parse cfg and build the whole simulation."""
        self.viewer = Viewer(self.cfg.viewer, sim=self.sim, app=self.app)

        # other enteties
        self._add_entities_from_cfg()

        # finally generate terrain if we have one
        if self.terrain:
            self.terrain.generate()

        logger.debug("Scene initialization complete.")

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

            logger.warning("skipping asset %r: %r", name, type(value))

    def reset(self):
        """Reset the scene to its initial state."""
        logger.debug("Resetting InteractiveScene...")
        for asset in self.assets.values():
            reset_fn = getattr(asset, "reset", None)
            if callable(reset_fn):
                reset_fn()

        if self.terrain:
            self.terrain.reset()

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
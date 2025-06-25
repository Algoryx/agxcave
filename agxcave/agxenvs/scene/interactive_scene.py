# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from __future__ import annotations

from typing import Dict, TYPE_CHECKING
from dataclasses import fields, MISSING
import logging

from agxcave.agxenvs.ui import Viewer
from agxcave.agxenvs.assets.asset_cfg import AssetBaseCfg
from agxcave.agxenvs.assets.asset_base import AssetBase
from agxcave.agxenvs.sensors import SensorCfg, Sensor
from agxcave.agxenvs.scene.materials import (
    ContactMaterialBaseCfg,
    TerrainContactMaterial,
)
from agxcave.agxenvs.terrains import TerrainGeneratorCfg, TerrainGenerator
from agxcave.agxenvs.utils.string import resolve_matching_names

if TYPE_CHECKING:
    from agxcave.agxenvs.scene import InteractiveSceneCfg


logger = logging.getLogger(__name__)


class InteractiveScene:
    def __init__(self, cfg: InteractiveSceneCfg, sim=None, app=None, root=None) -> None:
        """Initializes the scene with the provided configuration."""

        self.sim = sim  # Global AGX simulation
        self.app = app
        self.root = root
        self.cfg: InteractiveSceneCfg = cfg

        self.viewer: Viewer | None = None
        self.assets: Dict[str, AssetBase | Sensor] = {}
        self.sensors: Dict[str, Sensor] = {}
        self.terrain: TerrainGenerator | None = None
        self.contact_materials: Dict[str, TerrainContactMaterial] = {}

        logger.debug("Initializing InteractiveScene...")
        self._build_scene()

    def _build_scene(self):
        """Parse cfg and build the whole simulation."""
        self.viewer = Viewer(self.cfg.viewer, sim=self.sim, app=self.app)

        # other enteties
        self._add_entities_from_cfg()
        # When the terrain and the assets are in place we set up the contact materials
        self._configure_contact_materials()

        logger.debug("Scene initialization complete.")

    def _add_entities_from_cfg(self):
        """Instantiate everything that appears in cfg."""
        for f in fields(self.cfg):  # <– hier statt vars(...)
            name = f.name
            value = getattr(self.cfg, name)

            if value in (None, MISSING):
                continue

            # -------- terrain -------------------------------------------------
            if isinstance(value, TerrainGeneratorCfg):
                self.terrain = TerrainGenerator(value, self.root, self.sim)
                self.terrain.generate()
                continue

            # -------- assets --------------------------------------------------
            if isinstance(value, AssetBaseCfg):
                asset_cls = value.class_type  # z. B. GenericRobot
                asset = asset_cls(value, sim=self.sim)
                self.assets[name] = asset
                continue

            # -------- sensors -------------------------------------------------
            if isinstance(value, SensorCfg):
                sensor_cls = value.class_type
                sensor = sensor_cls(value, sim=self.sim)
                self.assets[name] = sensor
                self.sensors[name] = sensor
                continue

            # -------- contact materials -------------------------------------------------
            if isinstance(value, ContactMaterialBaseCfg):
                cm_cls = value.class_type
                assert (
                    self.terrain
                ), "Terrain must be initilized before contact material."
                contact_material = cm_cls(value, self.sim, self.terrain.terrain)
                self.contact_materials[name] = contact_material
                continue

            logger.warning("skipping asset %r: %r", name, type(value))

    def _configure_contact_materials(self) -> None:
        for name, cm in self.contact_materials.items():
            asset = self.get_asset(cm.cfg.asset_name)
            if not isinstance(asset, AssetBase):
                raise TypeError(
                    f"Contact-material “{name}” points at non-Asset “{asset!r}”"
                )
            cm.configure_contact_materials(asset)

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

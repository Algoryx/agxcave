from __future__ import annotations

from typing import TYPE_CHECKING
from collections.abc import Mapping
from dataclasses import fields
from types import MappingProxyType
import logging

import agx
import agxSDK
import agxOSG

from agxcave.agxenvs.scene.scene_decorator import SceneDecorator
from agxcave.agxenvs.assets.asset_cfg import AssetBaseCfg
from agxcave.agxenvs.assets.asset_base import AssetBase
from agxcave.agxenvs.assets.articulation import Articulation
from agxcave.agxenvs.assets.rigid_body import RigidBody
from agxcave.agxenvs.assets.rigid_body_collection import RigidBodyCollection
from agxcave.agxenvs.assets.mesh_object import MeshObject
from agxcave.agxenvs.sensors import SensorCfg, Sensor
from agxcave.agxenvs.scene.materials.contact_material import ContactMaterial
from agxcave.agxenvs.scene.materials.contact_material_cfg import ContactMaterialCfg
from agxcave.agxenvs.terrains import TerrainBase, TerrainBaseCfg
from agxcave.agxenvs.scene.gravity_cfg import GravityFieldCfg
from agxcave.agxenvs.relaxation_cfg import ResetRelaxationCfg
from agxcave.agxenvs.relaxation import ResetRelaxation, ResetRelaxationResult
from agxcave.agxenvs.utils.configclass import MISSING
from agxcave.agxenvs.sim import SimulationContext

if TYPE_CHECKING:
    from agxcave.agxenvs.scene import InteractiveSceneCfg

logger = logging.getLogger(__name__)


class InteractiveScene:
    def __init__(self, cfg: InteractiveSceneCfg, sim_ctx: SimulationContext) -> None:
        """Initializes the scene with the provided configuration."""

        self._closed = False
        self._sim_ctx = sim_ctx
        self.cfg: InteractiveSceneCfg = cfg

        self._assets: dict[str, AssetBase] = {}
        self._articulations: dict[str, Articulation] = {}
        self._rigid_bodies: dict[str, RigidBody] = {}
        self._rigid_body_collections: dict[str, RigidBodyCollection] = {}
        self._mesh_objects: dict[str, MeshObject] = {}
        self._terrain: TerrainBase | None = None
        self._target_frame: agx.ObserverFrame | None = None

        self._sensors: dict[str, Sensor] = {}
        self._sensor_cfgs: dict[str, SensorCfg] = {}

        self._contact_materials: dict[str, ContactMaterial] = {}
        self._contact_material_cfgs: dict[str, ContactMaterialCfg] = {}

        logger.debug("Initializing InteractiveScene...")
        self._build_scene()

    @property
    def assets(self) -> Mapping[str, AssetBase]:
        """All top-level assets in construction order, including custom asset types."""
        return MappingProxyType(self._assets)

    @property
    def articulations(self) -> Mapping[str, Articulation]:
        """Articulations indexed by scene configuration name."""
        return MappingProxyType(self._articulations)

    @property
    def rigid_bodies(self) -> Mapping[str, RigidBody]:
        """Single rigid-body assets indexed by scene configuration name."""
        return MappingProxyType(self._rigid_bodies)

    @property
    def rigid_body_collections(self) -> Mapping[str, RigidBodyCollection]:
        """Top-level collections; their members remain owned by the collection."""
        return MappingProxyType(self._rigid_body_collections)

    @property
    def mesh_objects(self) -> Mapping[str, MeshObject]:
        """Convex mesh assets indexed by scene configuration name."""
        return MappingProxyType(self._mesh_objects)

    @property
    def sensors(self) -> Mapping[str, Sensor]:
        """Sensors indexed by scene configuration name."""
        return MappingProxyType(self._sensors)

    @property
    def terrain(self) -> TerrainBase | None:
        """Terrain owned by the scene, if configured."""
        return self._terrain

    @property
    def target_frame(self) -> agx.ObserverFrame | None:
        """Target frame owned by the scene, if created."""
        return self._target_frame

    @property
    def contact_materials(self) -> Mapping[str, ContactMaterial]:
        """Configured contact materials indexed by scene configuration name."""
        return MappingProxyType(self._contact_materials)

    @property
    def sim(self) -> agxSDK.Simulation:
        """AGX simulation owned by the simulation context."""
        return self._sim_ctx.sim

    @property
    def app(self):
        """Application owned by the simulation context."""
        return self._sim_ctx.app

    @property
    def root(self):
        """Scene root owned by the simulation context."""
        return self._sim_ctx.root

    def _build_scene(self):
        """Parse cfg and build the whole simulation."""
        decorator_cfg = self.cfg.scene_decorator
        self.scene_decorator: SceneDecorator = decorator_cfg.class_type(decorator_cfg)

        # other enteties
        self._add_entities_from_cfg()
        # When the terrain and the assets are in place we set up the contact materials
        self._handle_contact_materials()
        if hasattr(self.cfg, "target_position") and self.cfg.target_position is not None:  # pyright: ignore[reportAttributeAccessIssue]
            # Create target frame visualization if configured
            self._create_target_frame_if_configured()
        # Sensors are added last so all scene entities they may reference exist.
        self._add_sensors_from_cfg()

        logger.debug("Scene initialization complete.")

    def _add_entities_from_cfg(self):
        """Instantiate non-sensor entities and collect sensor configurations."""
        for f in fields(self.cfg):  # <– hier statt vars(...)
            name = f.name
            value = getattr(self.cfg, name)

            if value in (None, MISSING):
                continue
            if isinstance(value, ResetRelaxationCfg):
                continue

            # -------- terrain -------------------------------------------------
            if isinstance(value, TerrainBaseCfg):
                terrain_cls = value.class_type
                self._terrain = terrain_cls(value)
                continue

            # -------- assets --------------------------------------------------
            if isinstance(value, AssetBaseCfg):
                asset_cls = value.class_type
                asset = asset_cls(value)
                self._register_asset(name, asset)
                continue

            # -------- sensors -------------------------------------------------
            if isinstance(value, SensorCfg):
                self._sensor_cfgs[name] = value
                continue

            # -------- contact materials ---------------------------------------
            if isinstance(value, ContactMaterialCfg):
                self._contact_material_cfgs[name] = value
                continue

            # -------- gravity fields ------------------------------------------
            if isinstance(value, GravityFieldCfg):
                gravity_cls = value.class_type
                gravity_cls(value)
                continue

            logger.warning("skipping asset %r: %r", name, type(value))

    def _add_sensors_from_cfg(self) -> None:
        """Instantiate sensors after the rest of the scene has been built."""
        for name, cfg in self._sensor_cfgs.items():
            self._sensors[name] = cfg.class_type(cfg)

    def _register_asset(self, name: str, asset: AssetBase) -> None:
        """Register one lifecycle participant and index its runtime category."""
        self._assets[name] = asset
        if isinstance(asset, Articulation):
            self._articulations[name] = asset
        elif isinstance(asset, RigidBody):
            self._rigid_bodies[name] = asset
        elif isinstance(asset, RigidBodyCollection):
            self._rigid_body_collections[name] = asset
        elif isinstance(asset, MeshObject):
            self._mesh_objects[name] = asset

    def _handle_contact_materials(self) -> None:
        # Loop through configs and delegate to ContactMaterial class
        for name, cfg in self._contact_material_cfgs.items():
            self._contact_materials[name] = cfg.class_type(cfg, self)

    def update(self, context):
        if self.scene_decorator is not None:
            self.scene_decorator.on_context(context)

    def reset(self):
        """Reset the scene to its initial state."""
        if self.terrain:
            self.terrain.reset()

        logger.debug("Resetting InteractiveScene...")
        for asset in self.assets.values():
            asset.reset()

        for sensor in self.sensors.values():
            sensor.reset()

    def close(self) -> None:
        for sensor in self.sensors.values():
            sensor.close()

        for asset in self.assets.values():
            asset.close()

        if self.terrain is not None:
            self.terrain.close()

    def post_reset_relaxation(self) -> ResetRelaxationResult:
        participants = [
            (name, asset, asset.cfg.relaxation.required)
            for name, asset in self.assets.items()
            if asset.cfg.relaxation.enabled
        ]
        self._sim_ctx.reset_sim_and_capture_time()
        try:
            with ResetRelaxation(
                participants,
                self.cfg.reset_relaxation,
                scene_type_name=type(self.cfg).__name__,
            ) as relaxation:
                if relaxation.result is not None:
                    return relaxation.result

                while not relaxation.done:
                    self._sim_ctx.step(render=self.cfg.reset_relaxation.render_relaxation)
                    result = relaxation.collect_relaxation_result()
                    if result is not None:
                        return result

                return relaxation.max_steps_result()
        finally:
            self._sim_ctx.reset_sim_and_capture_time()

    def get_asset(self, name: str) -> AssetBase | None:
        """Return any asset by name."""
        return self.assets.get(name, None)

    def _create_target_frame_if_configured(self):
        """Create target frame visualization if target_position is configured"""
        target_frame = self.get_or_create_target_frame()

        # Set position using transform
        transform = agx.AffineMatrix4x4()
        transform.setTranslate(agx.Vec3(*self.cfg.target_position))  # pyright: ignore[reportAttributeAccessIssue]
        target_frame.setTransform(transform)

    def get_or_create_target_frame(self, name: str = "target_frame") -> agx.ObserverFrame:
        """Return the existing target frame or create and register it once."""
        if self._target_frame is None:
            self._target_frame = agx.ObserverFrame(name)
            self.sim.add(self._target_frame)
            if self.root is not None:
                agxOSG.createVisual(self._target_frame, self.root, 0.8)
        return self._target_frame

    def get_target_frame(self) -> agx.ObserverFrame | None:
        return self.target_frame

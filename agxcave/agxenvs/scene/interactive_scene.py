from __future__ import annotations

from typing import Dict, TYPE_CHECKING
from dataclasses import fields
import logging

import agx
import agxSDK
import agxOSG

from agxcave.agxenvs.scene.scene_decorator import SceneDecorator
from agxcave.agxenvs.assets.asset_cfg import AssetBaseCfg
from agxcave.agxenvs.assets.asset_base import AssetBase
from agxcave.agxenvs.sensors import SensorCfg, Sensor
from agxcave.agxenvs.scene.materials.contact_material import ContactMaterial
from agxcave.agxenvs.scene.materials.contact_material_cfg import ContactMaterialCfg
from agxcave.agxenvs.scene.sky_box_cfg import SkyBoxCfg
from agxcave.agxenvs.terrains import TerrainModelCfg, TerrainModel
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

        self._sim_ctx = sim_ctx
        self.cfg: InteractiveSceneCfg = cfg

        self.assets: Dict[str, AssetBase] = {}
        self.sensors: Dict[str, Sensor] = {}
        self.terrain: TerrainModel | None = None

        self.contact_materials: Dict[str, ContactMaterial] = {}
        self.contact_material_cfgs: Dict[str, ContactMaterialCfg] = {}

        logger.debug("Initializing InteractiveScene...")
        self._build_scene()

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
        self.scene_decorator = SceneDecorator(self.cfg.scene_decorator)

        # other enteties
        self._add_entities_from_cfg()
        # When the terrain and the assets are in place we set up the contact materials
        self._handle_contact_materials()
        if hasattr(self.cfg, "target_position") and self.cfg.target_position is not None:  # pyright: ignore[reportAttributeAccessIssue]
            # Create target frame visualization if configured
            self._create_target_frame_if_configured()

        logger.debug("Scene initialization complete.")

    def _add_entities_from_cfg(self):
        """Instantiate everything that appears in cfg."""
        for f in fields(self.cfg):  # <– hier statt vars(...)
            name = f.name
            value = getattr(self.cfg, name)

            if value in (None, MISSING):
                continue
            if isinstance(value, ResetRelaxationCfg):
                continue

            # -------- terrain -------------------------------------------------
            if isinstance(value, TerrainModelCfg):
                self.terrain = TerrainModel(value, self.root, self.sim)
                continue

            # -------- assets --------------------------------------------------
            if isinstance(value, AssetBaseCfg):
                asset_cls = value.class_type
                asset = asset_cls(value)
                self.assets[name] = asset
                continue

            # -------- sensors -------------------------------------------------
            if isinstance(value, SensorCfg):
                sensor_cls = value.class_type
                sensor = sensor_cls(value)
                self.sensors[name] = sensor
                continue

            # -------- contact materials ---------------------------------------
            if isinstance(value, ContactMaterialCfg):
                self.contact_material_cfgs[name] = value
                continue

            # -------- gravity fields ------------------------------------------
            if isinstance(value, GravityFieldCfg):
                gravity_cls = value.class_type
                gravity_cls(value)
                continue

            # -------- skybox --------------------------------------------------
            if isinstance(value, SkyBoxCfg):
                # Skybox need shader state enabled. Enable if not explicitly disabled.
                if self.cfg.scene_decorator.enable_shader_state == False:
                    continue
                self.scene_decorator.sd.setEnableShaderState(True)

                skybox_cls = value.class_type
                skybox_cls(value)
                continue

            logger.warning("skipping asset %r: %r", name, type(value))

    def _handle_contact_materials(self) -> None:
        if self.sim is None:
            raise RuntimeError("Cannot setup contact material without sim.")
        # Loop through configs and delegate to ContactMaterial class
        for name, cfg in self.contact_material_cfgs.items():
            handler = ContactMaterial(cfg, self.sim, self)
            handler.setup()
            handler.apply_parameters()
            self.contact_materials[name] = handler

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
            reset_fn = getattr(sensor, "reset", None)
            if callable(reset_fn):
                reset_fn()

    def post_reset_relaxation(self) -> ResetRelaxationResult:
        participants = [
            (name, asset, asset.cfg.relaxation.required)
            for name, asset in self.assets.items()
            if asset.cfg.relaxation.enabled
        ]
        self.sim.setTimeStamp(0.0)  # type: ignore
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
            self.sim.setTimeStamp(0.0)  # type: ignore

    def get_asset(self, name: str) -> AssetBase | None:
        """Return any asset by name."""
        return self.assets.get(name, None)

    def _create_target_frame_if_configured(self):
        """Create target frame visualization if target_position is configured"""
        # Create observer frame with just a name (simplest approach)
        self.target_frame = agx.ObserverFrame("target_frame")

        # Set position using transform
        transform = agx.AffineMatrix4x4()
        transform.setTranslate(agx.Vec3(*self.cfg.target_position))  # pyright: ignore[reportAttributeAccessIssue]
        self.target_frame.setTransform(transform)

        # Add to simulation
        self.sim.add(self.target_frame)
        # Create visual representation with coordinate axes
        agxOSG.createVisual(self.target_frame, self.root, 0.8)

    def get_target_frame(self):
        return self.target_frame

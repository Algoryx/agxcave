from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import fields
from enum import Enum, auto
from functools import singledispatchmethod
from types import MappingProxyType
from typing import TYPE_CHECKING

import agxSDK
import agxRender

from agxcave.agxenvs.assets.articulation import Articulation
from agxcave.agxenvs.assets.asset_base import AssetBase
from agxcave.agxenvs.assets.asset_cfg import AssetBaseCfg
from agxcave.agxenvs.assets.rigid_body import RigidBody
from agxcave.agxenvs.assets.rigid_body_collection import RigidBodyCollection
from agxcave.agxenvs.relaxation import ResetRelaxation, ResetRelaxationResult
from agxcave.agxenvs.scene.frame import Frame
from agxcave.agxenvs.scene.frame_cfg import FrameCfg
from agxcave.agxenvs.scene.gravity_cfg import GravityFieldCfg
from agxcave.agxenvs.scene.materials.contact_material import ContactMaterial
from agxcave.agxenvs.scene.materials.contact_material_cfg import ContactMaterialCfg
from agxcave.agxenvs.scene.scene_decorator import StepContext
from agxcave.agxenvs.sensors import Sensor, SensorCfg
from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.terrains import TerrainBase, TerrainBaseCfg
from agxcave.agxenvs.ui import Viewer
from agxcave.agxenvs.utils.cleanup import CleanupStack

if TYPE_CHECKING:
    import agxSensor

    from agxcave.agxenvs.scene import InteractiveSceneCfg

logger = logging.getLogger(__name__)


class _BuildPhase(Enum):
    """Group entity configs by their construction dependencies.

    CREATE builds independent scene objects, such as assets and terrain.
    CONFIGURE sets up interactions between created objects, such as contact materials.
    ATTACH builds consumers of the configured scene, such as sensors.

    Each phase completes before the next begins. Within a phase, entries follow
    config declaration order.
    """

    CREATE = auto()
    CONFIGURE = auto()
    ATTACH = auto()


class InteractiveScene:
    """Construct and manage configured scene entities and their lifecycle.

    Requires a SimulationContext for the active AGX environment. The context
    controls simulation teardown; close the scene before closing the context.

    Entities are registered by config field name. Registry mappings are
    read-only, but their entities remain mutable. Collection members belong
    to their collection and are not registered separately.

    ManagerBasedEnv coordinates scene reset, reset events, and relaxation.
    """

    _NON_ENTITY_CFG_FIELDS = frozenset({"viewer", "scene_decorator", "reset_relaxation"})
    """Configuration fields handled outside entity registration."""

    def __init__(self, cfg: InteractiveSceneCfg, sim_ctx: SimulationContext) -> None:
        """Validate required config values and immediately construct the scene."""

        self._sim_ctx = sim_ctx
        self.cfg: InteractiveSceneCfg = cfg
        self.cfg.validate()

        self._assets: dict[str, AssetBase] = {}
        self._articulations: dict[str, Articulation] = {}
        self._rigid_bodies: dict[str, RigidBody] = {}
        self._rigid_body_collections: dict[str, RigidBodyCollection] = {}
        self._terrain: TerrainBase | None = None
        self._frames: dict[str, Frame] = {}

        self._sensors: dict[str, Sensor] = {}
        self._contact_materials: dict[str, ContactMaterial] = {}
        self._viewer: Viewer | None = None

        # Clean up partially constructed scene resources on failure. The exception then propagates to the caller.
        with CleanupStack() as rollback:
            rollback.callback(self.close)
            # TODO: Should this also be a property instead, and then add an if None check in close before closing this?
            self.scene_decorator = cfg.scene_decorator.class_type(cfg.scene_decorator)

            logger.debug("Initializing InteractiveScene...")
            self._build_scene()

            self._viewer = self._create_viewer()
            self._sim_ctx.viewer = self._viewer
            # Remove cleanup callbacks from the stack so that they don't automatically run at the end of this block.
            rollback.pop_all()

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
    def sensors(self) -> Mapping[str, Sensor]:
        """Sensors indexed by scene configuration name."""
        return MappingProxyType(self._sensors)

    @property
    def terrain(self) -> TerrainBase | None:
        """Terrain owned by the scene, if configured."""
        return self._terrain

    @property
    def frames(self) -> Mapping[str, Frame]:
        """Independent world-space frames indexed by scene configuration name."""
        return MappingProxyType(self._frames)

    @property
    def contact_materials(self) -> Mapping[str, ContactMaterial]:
        """Configured contact materials indexed by scene configuration name."""
        return MappingProxyType(self._contact_materials)

    @property
    def viewer(self) -> Viewer | None:
        """Camera controller, absent when unconfigured or rendering is disabled."""
        return self._viewer

    @property
    def sim(self) -> agxSDK.Simulation:
        """AGX simulation owned by the simulation context."""
        return self._sim_ctx.sim

    @property
    def app(self) -> agxRender.Application | None:
        """Application owned by the simulation context."""
        return self._sim_ctx.app

    @property
    def root(self) -> None:
        """agxRender visuals are global and do not use a scene root."""
        return None

    def _build_scene(self) -> None:
        """Build enabled entity config fields in dependency phases.

        Fields in _NON_ENTITY_CFG_FIELDS are handled separately; None disables
        an entry. Declaration order is preserved within each build phase.
        Entries without a registered construction handler raise TypeError before
        any phased entities are constructed.
        """
        # Group enabled entity configs by phase, preserving declaration order in each group.
        phases: dict[_BuildPhase, list[tuple[str, object]]] = {
            _BuildPhase.CREATE: [],
            _BuildPhase.CONFIGURE: [],
            _BuildPhase.ATTACH: [],
        }
        dispatcher = vars(InteractiveScene)["_add_entity"].dispatcher
        unsupported = dispatcher.dispatch(object)
        for config_field in fields(self.cfg):
            name = config_field.name
            if name in self._NON_ENTITY_CFG_FIELDS:
                continue
            cfg = getattr(self.cfg, name)
            if cfg is None:
                continue
            if dispatcher.dispatch(type(cfg)) is unsupported:
                raise TypeError(f"Unsupported scene entry {name!r}: {type(cfg).__name__}")
            phases[self._build_phase(cfg)].append((name, cfg))

        # Construct all CREATE entries, then CONFIGURE entries, then ATTACH entries.
        for entries in phases.values():
            for name, cfg in entries:
                self._add_entity(cfg, name)

        self._attach_scene_geometry_to_sensors()
        logger.debug("Scene initialization complete.")

    def _attach_scene_geometry_to_sensors(self) -> None:
        """Adds geometry to the sensor environment once when a sensor needs it."""
        # Pass local references to the callback instead of self to pevent cyclical references that are slower for Python
        # to garbage collect.
        assets = self._assets.values()
        terrain = self._terrain
        is_geometry_registered = False

        def register_geometry(environment: agxSensor.Environment) -> None:
            nonlocal is_geometry_registered
            if is_geometry_registered:
                return
            for asset in assets:
                asset.add_to_sensor_environment(environment)
            if terrain is not None:
                terrain.add_to_sensor_environment(environment)
            is_geometry_registered = True

        for sensor in self._sensors.values():
            sensor.attach_scene_geometry(register_geometry)

    def _create_viewer(self) -> Viewer | None:
        """Create the camera controller when configured and rendering is enabled."""
        viewer_cfg = self.cfg.viewer
        if viewer_cfg is not None and self._sim_ctx.render_interval > 0:
            return viewer_cfg.class_type(viewer_cfg)
        return None

    @singledispatchmethod
    def _build_phase(self, cfg: object) -> _BuildPhase:
        """Select a config's build phase by type, defaulting to CREATE."""
        return _BuildPhase.CREATE

    @_build_phase.register
    def _contact_material_build_phase(self, cfg: ContactMaterialCfg) -> _BuildPhase:
        return _BuildPhase.CONFIGURE

    @_build_phase.register
    def _sensor_build_phase(self, cfg: SensorCfg) -> _BuildPhase:
        return _BuildPhase.ATTACH

    @singledispatchmethod
    def _add_entity(self, cfg: object, name: str) -> None:
        """Reject scene entries without a registered construction handler."""
        raise TypeError(f"Unsupported scene entry {name!r}: {type(cfg).__name__}")

    @_add_entity.register
    def _add_terrain(self, cfg: TerrainBaseCfg, name: str) -> None:
        if self._terrain is not None:
            raise ValueError(f"Cannot add terrain {name!r}: the scene already has a terrain.")
        self._terrain = cfg.class_type(cfg)

    @_add_entity.register
    def _add_asset(self, cfg: AssetBaseCfg, name: str) -> None:
        asset = cfg.class_type(cfg)
        self._assets[name] = asset
        self._index_asset(asset, name)

    @_add_entity.register
    def _add_sensor(self, cfg: SensorCfg, name: str) -> None:
        self._sensors[name] = cfg.class_type(cfg)

    @_add_entity.register
    def _add_contact_material(self, cfg: ContactMaterialCfg, name: str) -> None:
        self._contact_materials[name] = cfg.class_type(cfg, self)

    @_add_entity.register
    def _add_frame(self, cfg: FrameCfg, name: str) -> None:
        self._frames[name] = cfg.class_type(cfg.replace(name=name))

    @_add_entity.register
    def _add_gravity(self, cfg: GravityFieldCfg, name: str) -> None:
        cfg.class_type(cfg)

    @singledispatchmethod
    def _index_asset(self, asset: AssetBase, name: str) -> None:
        """Custom asset types participate through the common registry only."""

    @_index_asset.register
    def _index_articulation(self, asset: Articulation, name: str) -> None:
        self._articulations[name] = asset

    @_index_asset.register
    def _index_rigid_body(self, asset: RigidBody, name: str) -> None:
        self._rigid_bodies[name] = asset

    @_index_asset.register
    def _index_rigid_body_collection(self, asset: RigidBodyCollection, name: str) -> None:
        self._rigid_body_collections[name] = asset

    def update_overlay(self, context: StepContext) -> None:
        """Update the display overlay from the supplied step context."""
        self.scene_decorator.on_context(context)

    def reset(self) -> None:
        """Reset terrain, assets, configured frame poses, then sensor buffers.

        Apply reset events and call post_reset_relaxation() afterward.
        """
        if self.terrain:
            self.terrain.reset()

        logger.debug("Resetting InteractiveScene...")
        for asset in self.assets.values():
            asset.reset()

        for frame in self.frames.values():
            frame.reset()

        for sensor in self.sensors.values():
            sensor.reset()

    def close(self) -> None:
        """Close the viewer and sensors, hide frame axes, then close assets, terrain and decorator.

        Every cleanup is attempted, even when one raises. Simulation teardown
        handles remaining AGX objects.
        """
        # Callbacks run in reverse registration order when the block exits, even if one raises.
        with CleanupStack() as cleanup:
            cleanup.callback(self.scene_decorator.close)
            if self._terrain is not None:
                cleanup.callback(self._terrain.close)
            for asset in reversed(self._assets.values()):
                cleanup.callback(asset.close)
            for frame in reversed(self._frames.values()):
                cleanup.callback(frame.set_debug_vis, False)
            for sensor in reversed(self._sensors.values()):
                cleanup.callback(sensor.close)
            if self._viewer is not None:
                # TODO: If the viewer is added to the context, the context should be responsible for closing it.
                if self._sim_ctx.viewer is self._viewer:
                    self._sim_ctx.viewer = None
                cleanup.callback(self._viewer.close)

    def post_reset_relaxation(self) -> ResetRelaxationResult:
        """Step the simulation to settle participating assets after reset events.

        Uses asset cfg.relaxation settings and scene cfg.reset_relaxation.
        Resets simulation and capture times before and after relaxation, even
        when disabled or on failure. Reset sensor buffers before collecting
        initial observations.
        """
        participants = [
            (name, asset, asset.cfg.relaxation.required)
            for name, asset in self.assets.items()
            if asset.cfg.relaxation.enabled
        ]
        self._reset_time()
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
            self._reset_time()

    def _reset_time(self) -> None:
        """Rewind the clocks and notify assets of the simulation time shift."""
        sim = self._sim_ctx.sim
        previous_time = sim.getTimeStamp()
        try:
            self._sim_ctx.reset_sim_and_capture_time()
        finally:
            time_shift = sim.getTimeStamp() - previous_time
            if time_shift != 0.0:
                for asset in self.assets.values():
                    asset.on_simulation_time_changed(time_shift)

    def get_asset(self, name: str) -> AssetBase | None:
        """Return a top-level asset by config field name, or None if absent."""
        return self.assets.get(name, None)

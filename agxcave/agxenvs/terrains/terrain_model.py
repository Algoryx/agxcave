from __future__ import annotations

from typing import TYPE_CHECKING
from abc import ABC, abstractmethod
import numpy as np

import agx
import agxCollide
import agxOSG
import agxSDK
import agxTerrain

from agxPythonModules.utils.numpy_utils import wrap_vector_as_numpy_array
from agxPythonModules.utils.environment import application, simulation, root

from agxcave.agxenvs.scene.materials.contact_material_cfg import TerrainMaterialVariant
from agxcave.agxenvs.relaxation import ResetRelaxationStatus

if TYPE_CHECKING:
    from .terrain_model_cfg import DeformableTerrainCfg, RigidTerrainCfg, TerrainBaseCfg


class TerrainBase(ABC):
    _geometry: agxCollide.Geometry
    _height_field: agxCollide.HeightField

    def __init__(self, cfg: TerrainBaseCfg) -> None:
        self.cfg = cfg
        self.sim = simulation()
        self._rng = np.random.default_rng(cfg.seed)

        source_cfg = cfg.heightfield
        self._height_source = source_cfg.class_type(source_cfg)

    @property
    def geometry(self) -> agxCollide.Geometry:
        return self._geometry

    @property
    def height_field(self) -> agxCollide.HeightField:
        return self._height_field

    @property
    def resolution(self) -> tuple[int, int]:
        return (
            self._height_field.getResolutionX(),
            self._height_field.getResolutionY(),
        )

    @property
    def size(self) -> tuple[float, float]:
        size = self._height_field.getSize()
        return size.x(), size.y()

    @abstractmethod
    def reset(self) -> None: ...

    @abstractmethod
    def get_material(
        self,
        variant: TerrainMaterialVariant,
    ) -> agx.Material: ...

    def prepare_reset_relaxation(self) -> None:
        """The scene steps the simulation before collecting terrain status."""

    def reset_relaxation_status(self) -> ResetRelaxationStatus:
        """Rigid terrain has no avalanche work to settle."""
        return ResetRelaxationStatus(relaxed=True, name=self.cfg.name)

    def finalize_reset_relaxation(self) -> None:
        """Terrain relaxation does not modify persistent native settings."""

    def close(self) -> None:
        """Release resources that are not automatically garbage collected, e.g. AGX StepEventListeners."""
        pass


def numpy_to_real_vector(values: np.ndarray) -> agx.RealVector:
    result = agx.RealVector()
    result.resize(values.size)

    view = wrap_vector_as_numpy_array(result, np.float64)
    view[:] = values.ravel(order="F")

    return result


def set_heightfield_heights(
    height_field: agxCollide.HeightField,
    heights: np.ndarray,
) -> None:
    height_field.setHeights(numpy_to_real_vector(heights), False)


class RigidTerrain(TerrainBase):
    cfg: RigidTerrainCfg

    def __init__(self, cfg: RigidTerrainCfg):
        super().__init__(cfg)

        self._height_field = self._create_height_field()
        self._geometry = agxCollide.Geometry(self._height_field)
        self._geometry.setName(cfg.name)

        self.sim.add(self._geometry)
        self._set_material()
        if application().hasRenderContext():
            self._set_visual()
        self._regenerate()

    def reset(self) -> None:
        if self.cfg.regenerate_each_episode:
            self._regenerate()

    def get_material(
        self,
        variant: TerrainMaterialVariant,
    ) -> agx.Material:
        if variant != "terrain":
            raise ValueError("RigidTerrain only exposes the 'terrain' material variant.")

        material = self._geometry.getMaterial()
        if material is None:
            raise RuntimeError("RigidTerrain geometry has no material.")
        return material

    def _create_height_field(self) -> agxCollide.HeightField:
        nx, ny = self.cfg.num_elements_x, self.cfg.num_elements_y
        sx = (nx - 1) * self.cfg.element_size
        sy = (ny - 1) * self.cfg.element_size

        height_field = agxCollide.HeightField(nx, ny, sx, sy)
        height_field.setDynamic(False)
        return height_field

    def _set_visual(self) -> None:
        node = agxOSG.createVisual(self._geometry, root())
        r, g, b = self.cfg.color
        agxOSG.setDiffuseColor(node, agx.Vec4f(r, g, b, 1.0))
        if self.cfg.texture is not None:
            agxOSG.setTexture(node, self.cfg.texture, True, agxOSG.DIFFUSE_TEXTURE, *self.cfg.texture_scale)

    def _set_material(self) -> None:
        mm: agxSDK.MaterialManager = self.sim.getMaterialManager()
        material = mm.getMaterial(self.cfg.material_name)
        if material is None:
            material = agx.Material(self.cfg.material_name)
        self._geometry.setMaterial(material)

    def _regenerate(self) -> None:
        data = self._height_source.generate(
            resolution=self.resolution,
            size=self.size,
            rng=self._rng,
        )

        set_heightfield_heights(self._height_field, data.heights)

        self._geometry.setPosition(agx.Vec3(*data.position_xy, 0.0))


_MATERIAL_MAP: dict[TerrainMaterialVariant, int] = {
    "terrain": agxTerrain.Terrain.MaterialType_TERRAIN,
    "particle": agxTerrain.Terrain.MaterialType_PARTICLE,
}


class DeformableTerrain(TerrainBase):
    cfg: DeformableTerrainCfg

    def __init__(self, cfg: DeformableTerrainCfg) -> None:
        cfg.validate()
        super().__init__(cfg)

        self.terrain = agxTerrain.Terrain(
            cfg.num_elements_x,
            cfg.num_elements_y,
            cfg.element_size,
            cfg.max_depth,
        )
        self.terrain.getProperties().setSoilParticleSizeScaling(cfg.soil_particle_size_scaling)
        self.terrain.setName(cfg.name)
        self.sim.add(self.terrain)

        self._height_field = self.terrain.getHeightField()
        self._geometry = self._height_field.getGeometry()
        self._geometry.setName(cfg.name)

        self._load_material()

        self._initial_heights: np.ndarray | None = None

        # Always initialize the terrain so it is valid before the first environment reset.
        heights = self._generate_and_apply()

        if not cfg.regenerate_each_episode:
            self._initial_heights = heights

        agxTerrain.TerrainJournalRecorder.addTerrainJournalRecorders(
            self.sim,
            useLiveUpdates=True,
        )

    @property
    def renderer(self) -> agxOSG.TerrainVoxelRenderer:
        if not hasattr(self, "_renderer"):
            r = agxOSG.TerrainVoxelRenderer(self.terrain, root())
            # Update terrain visuals according to config
            agxOSG.setRoughness(r.getNode(), self.cfg.visual_roughness, True)
            red, green, blue = self.cfg.visual_specular_color
            agxOSG.setSpecularColor(r.getNode(), agx.Vec4f(red, green, blue, 1.0), True)
            if application().getSceneDecorator().getEnableShaderState():
                red, green, blue = self.cfg.shader_diffuse_color
                agxOSG.setDiffuseColor(r.getNode(), agx.Vec4f(red, green, blue, 1.0), True)
            agxOSG.setGamma(r.getNode(), self.cfg.visual_gamma, True)

            r.setRenderCompaction(self.cfg.render_compaction)
            r.setRenderHeights(self.cfg.render_heights, agx.RangeReal(-1.25, 1.25))
            r.setRenderSoilParticles(self.cfg.debug_render_particles)
            self._renderer = r
            self.sim.add(r)
        return self._renderer

    def _load_material(self) -> None:
        material_name = self.cfg.terrain_material

        success = self.terrain.loadLibraryMaterial(material_name)
        if not success:
            available = self.terrain.getAvailableLibraryMaterials()

            raise RuntimeError(
                f"Could not load terrain-library material {material_name!r}. "
                f"Available names are:\n  " + "\n  ".join(sorted(available))
            )

    def _generate_and_apply(self) -> np.ndarray:
        data = self._height_source.generate(
            resolution=self.resolution,
            size=self.size,
            rng=self._rng,
        )

        self._set_heights(data.heights)
        self._set_position_xy(data.position_xy)

        return data.heights.copy()

    def _set_heights(self, heights: np.ndarray) -> None:
        self.terrain.setHeights(
            numpy_to_real_vector(heights),
            flipY=False,
            resetCompaction=True,
        )
        self._apply_initial_compaction()

    def _apply_initial_compaction(self) -> None:
        # Height resets restore AGX's nominal state. Apply authored initial state
        # here, not each step, so loading/episode resets agree and soil can settle.
        compaction = self.cfg.initial_compaction
        if compaction == 1.0:
            return
        depth = self.cfg.initial_compaction_depth
        if depth is None:
            self.terrain.setCompaction(compaction)
        else:
            grid = self.terrain.getTerrainGridControl()
            for x in range(self.cfg.num_elements_x):
                for y in range(self.cfg.num_elements_y):
                    grid.setSurfaceCompactionToDepth(agx.Vec2i64(x, y), compaction, depth)

    def _set_position_xy(self, position_xy: np.ndarray) -> None:
        position: agx.Vec3 = self.terrain.getPosition()
        position[:2] = position_xy
        self.terrain.setPosition(position)

    def reset(self) -> None:
        soil = self.terrain.getSoilSimulationInterface()
        soil.getGranularBodySystem().clearAllParticles()

        if self.cfg.regenerate_each_episode:
            self._generate_and_apply()
        else:
            assert self._initial_heights is not None
            self._set_heights(self._initial_heights)

        if application().hasRenderContext():
            self.renderer.last(self.sim.getTimeStamp())

        self.terrain.triggerForceAvalancheAll()

    def reset_relaxation_status(self) -> ResetRelaxationStatus:
        """Query last-step movement and pending work after the scene steps AGX."""
        avalanching = self.terrain.isAvalanching()
        queued = self.terrain.hasQueuedAvalancheVertices()
        return ResetRelaxationStatus(
            relaxed=not avalanching and not queued,
            name=self.cfg.name,
            reason="avalanching" if avalanching else ("avalanche_work_pending" if queued else None),
            metrics={"avalanching": float(avalanching), "queued_avalanche_vertices": float(queued)},
        )

    def get_material(
        self,
        variant: TerrainMaterialVariant,
    ) -> agx.Material:
        try:
            material_type = _MATERIAL_MAP[variant]
        except KeyError as exc:
            allowed = ", ".join(_MATERIAL_MAP)
            raise ValueError(f"Unknown material variant {variant!r}; choose one of {allowed}.") from exc

        return self.terrain.getMaterial(material_type)

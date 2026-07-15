# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from __future__ import annotations

from abc import ABC, abstractmethod
import logging
from typing import TYPE_CHECKING, ClassVar, Mapping
import numpy as np
import artificial_terrains as at
from scipy.interpolate import RegularGridInterpolator

import agx
import agxCollide
import agxOSG
import agxSDK
import agxTerrain

from agxPythonModules.utils.numpy_utils import wrap_vector_as_numpy_array
from agxPythonModules.utils.environment import simulation, root

from agxcave.agxenvs.scene.materials.contact_material_cfg import TerrainMaterialVariant
from .terrain_numpy_io import (
    load_npz_terrain,
)

if TYPE_CHECKING:
    from .terrain_model_cfg import DeformableTerrainCfg, RigidTerrainCfg, TerrainBaseCfg

log = logging.getLogger(__name__)


class TerrainBase(ABC):
    np_rng: np.random.Generator

    def __init__(
        self,
        cfg: TerrainBaseCfg,
    ) -> None:
        self.cfg = cfg
        self.sim = simulation()
        self.np_rng = np.random.default_rng(cfg.seed)
        self._terrain_heights: np.ndarray | None = None
        self._height_interpolator: RegularGridInterpolator | None = None

    @abstractmethod
    def reset(self):
        raise NotImplementedError

    @abstractmethod
    def get_material(self, variant: TerrainMaterialVariant) -> agx.Material:
        raise NotImplementedError

    @abstractmethod
    def _create_heights_vector(self) -> agx.RealVector:
        raise NotImplementedError

    @abstractmethod
    def _set_heights_from_vector(self, heights: agx.RealVector) -> None:
        raise NotImplementedError

    @property
    @abstractmethod
    def height_field(self) -> agxCollide.HeightField:
        raise NotImplementedError

    @property
    @abstractmethod
    def position_xy(self) -> np.ndarray:
        raise NotImplementedError

    @property
    def resolution(self) -> tuple[int, int]:
        height_field = self.height_field
        return height_field.getResolutionX(), height_field.getResolutionY()

    @property
    def size(self) -> tuple[float, float]:
        height_field_size = self.height_field.getSize()
        return height_field_size.x(), height_field_size.y()

    def evaluate_artificial_terrain_config(self):

        # Create base-config for Size (meters) and GridSize (number of points)
        base_cfg = [
            ("Size", list(self.size)),
            ("GridSize", list(self.resolution)),
        ]
        # Combine configs
        combined_cfg = base_cfg + self.cfg.artificial_terrains_cfg
        # Run artificial terrains
        at.run(combined_cfg)
        # Get resultant terrain
        terrain = at.get_terrain()

        return terrain

    def build_heightfield_data(self) -> tuple[np.ndarray, np.ndarray]:
        if self.cfg.terrain_npz_file:
            heights, extent = load_npz_terrain(self.cfg.terrain_npz_file)
            x_min, x_max, y_min, y_max = extent
            position_xy = np.array(
                [(x_min + x_max) * 0.5, (y_min + y_max) * 0.5],
                dtype=np.float64,
            )
        else:
            terrain = self.evaluate_artificial_terrain_config()
            assert terrain is not None
            heights = np.asarray(terrain.array, dtype=np.float64)
            extent = np.asarray(terrain.extent, dtype=np.float64)
            position_xy = np.asarray(terrain.position, dtype=np.float64)

        self.validate_heightfield_data(heights, extent)

        return heights, position_xy

    def validate_heightfield_data(self, heights: np.ndarray, extent: np.ndarray) -> None:
        self.validate_heightfield_resolution(heights)
        self.validate_heightfield_size(heights, extent)

    def validate_heightfield_resolution(self, heights: np.ndarray) -> None:
        expected_shape = self.resolution
        if heights.shape != expected_shape:
            npz_nx, npz_ny = heights.shape
            raise ValueError(
                "Terrain heights shape mismatch: "
                f"got {heights.shape}, expected terrain shape {expected_shape}. "
                f"Set DeformableTerrainCfg(num_elements_x={npz_nx}, num_elements_y={npz_ny})."
            )

    def validate_heightfield_size(self, heights: np.ndarray, extent: np.ndarray) -> None:
        x_min, x_max, y_min, y_max = extent
        extent_size = np.array([x_max - x_min, y_max - y_min], dtype=np.float64)
        expected_size = np.array(self.size, dtype=np.float64)
        if not np.allclose(extent_size, expected_size):
            nx, _ = heights.shape
            np_elem_size_x = extent_size[0] / max(nx - 1, 1)
            raise ValueError(
                "Terrain extent size mismatch: "
                f"got {extent_size.tolist()}, expected terrain size {expected_size.tolist()}. "
                f"Set DeformableTerrainCfg(element_size={np_elem_size_x:.6g}) "
                f"(current element_size={self.cfg.element_size:.6g})."
            )

    def set_heights(self, new_heights: np.ndarray):
        heights = self._create_heights_vector()
        np_heights = wrap_vector_as_numpy_array(heights, np.float64)
        height_array = np.asarray(new_heights, dtype=np.float64).reshape(self.resolution)
        np_heights[:] = height_array.ravel(order="F")
        self._set_heights_from_vector(heights)
        self._terrain_heights = height_array.copy()
        self._height_interpolator = None

    @property
    def height_interpolator(self) -> RegularGridInterpolator:
        if self._height_interpolator is None:
            sx, sy = self.size
            rx, ry = self.resolution
            x0 = np.linspace(-sx / 2.0, sx / 2.0, rx, dtype=np.float64)
            y0 = np.linspace(-sy / 2.0, sy / 2.0, ry, dtype=np.float64)
            if self._terrain_heights is None:
                self._terrain_heights = np.zeros(self.resolution, dtype=np.float64)
            self._height_interpolator = RegularGridInterpolator(
                (x0, y0),
                self._terrain_heights,
                bounds_error=False,
                fill_value=None,
            )
        return self._height_interpolator

    def get_height_at(self, point: np.ndarray | agx.Vec3) -> float:
        if hasattr(point, "x") and hasattr(point, "y"):
            xy = np.array([point.x(), point.y()], dtype=np.float64)
        else:
            xy = np.asarray(point, dtype=np.float64)[..., :2]

        local_xy = xy - self.position_xy
        height = self.height_interpolator(local_xy)
        return float(height.squeeze())


class DeformableTerrain(TerrainBase):
    _MATERIAL_MAP: ClassVar[Mapping[TerrainMaterialVariant, int]] = {
        "terrain": agxTerrain.Terrain.MaterialType_TERRAIN,
        "particle": agxTerrain.Terrain.MaterialType_PARTICLE,
    }

    cfg: DeformableTerrainCfg
    terrain: agxTerrain.Terrain
    _renderer: agxOSG.TerrainVoxelRenderer
    _initial_heights: np.ndarray

    def __init__(
        self,
        cfg: DeformableTerrainCfg,
    ) -> None:
        super().__init__(cfg)
        self.terrain: agxTerrain.Terrain = agxTerrain.Terrain(
            cfg.num_elements_x, cfg.num_elements_y, cfg.element_size, cfg.max_depth
        )
        self.terrain.setName(cfg.name)
        self.sim.add(self.terrain)

        # initialize and cache heights from func and load terrain material
        if self.cfg.regenerate_each_episode:
            # Do nothing, a new terrain will be generated each reset
            # Thus, we don't need to store any initial heightfield
            pass
        else:
            self._initial_heights = self.build_heightfield()
        self.load_terrain_material(cfg.terrain_material)

        # Enable sending terrain to browser/SimulationView
        agxTerrain.TerrainJournalRecorder.addTerrainJournalRecorders(self.sim, useLiveUpdates=True)

    def build_heightfield(self) -> np.ndarray:
        heights, position_xy = self.build_heightfield_data()
        flat_array = heights.ravel()

        self.set_heights(flat_array)

        # Update xy of agx.Terrain from artificial-terrain extent/position
        terrain_pos: agx.Vec3 = self.terrain.getPosition()  # type: ignore
        terrain_pos[:2] = position_xy
        self.terrain.setPosition(terrain_pos)

        return flat_array

    def load_terrain_material(self, name: str):
        success = self.terrain.loadLibraryMaterial(name)  # type: ignore
        if not success:
            available = self.terrain.getAvailableLibraryMaterials()
            raise RuntimeError(
                f"Could not load terrain-library material {name!r}. "
                f"Available names are:\n  " + "\n  ".join(sorted(available))  # type: ignore
            )

    @property
    def renderer(self) -> agxOSG.TerrainVoxelRenderer:
        if not hasattr(self, "_renderer"):
            r = agxOSG.TerrainVoxelRenderer(self.terrain, root())
            r.setRenderCompaction(self.cfg.render_compaction)
            r.setRenderHeights(self.cfg.render_heights, agx.RangeReal(-1.25, 1.25))
            r.setRenderSoilParticles(self.cfg.render_particles)
            self._renderer = r
            self.sim.add(r)
        return self._renderer

    def reset(self):
        ssi = self.terrain.getSoilSimulationInterface()
        ssi.getGranularBodySystem().clearAllParticles()

        if self.cfg.regenerate_each_episode:
            self.build_heightfield()
        else:
            self.set_heights(self._initial_heights)

        if self.renderer:
            self.renderer.last(self.sim.getTimeStamp())

        self.terrain.triggerForceAvalancheAll()

    def _create_heights_vector(self) -> agx.RealVector:
        return self.terrain.getResizedHeightField(1, 1)  # type: ignore

    def _set_heights_from_vector(self, heights: agx.RealVector) -> None:
        self.terrain.setHeights(heights, flipY=False, resetCompaction=True)

    def get_material(self, variant: TerrainMaterialVariant) -> agx.Material:
        try:
            mat_type = self._MATERIAL_MAP[variant]
        except KeyError as e:
            allowed = ", ".join(self._MATERIAL_MAP)
            raise ValueError(f"Unknown variant {variant!r}; choose one of {allowed}") from e

        return self.terrain.getMaterial(mat_type)  # type: ignore

    @property
    def height_field(self) -> agxCollide.HeightField:
        return self.terrain.getHeightField()

    @property
    def position_xy(self) -> np.ndarray:
        position = self.terrain.getPosition()
        return np.array([position.x(), position.y()], dtype=np.float64)


class RigidTerrain(TerrainBase):
    cfg: RigidTerrainCfg
    _geometry: agxCollide.Geometry
    _height_field: agxCollide.HeightField

    def __init__(
        self,
        cfg: RigidTerrainCfg,
    ) -> None:
        super().__init__(cfg)

        self._mat = self._get_or_create_material()
        self._height_field = self._create_height_field()
        self._geometry = self._build_geometry(self._height_field)

        heights, position_xy = self.build_heightfield_data()
        self._geometry.setPosition(agx.Vec3(position_xy[0], position_xy[1], 0.0))
        self.set_heights(heights)

        self.sim.add(self._geometry)
        self._create_visual()

    @property
    def height_field(self) -> agxCollide.HeightField:
        return self._height_field

    @property
    def position_xy(self) -> np.ndarray:
        position = self._geometry.getPosition()
        return np.array([position.x(), position.y()], dtype=np.float64)

    def _get_or_create_material(self) -> agx.Material:
        mm: agxSDK.MaterialManager = self.sim.getMaterialManager()
        material: agx.Material = mm.getMaterial(self.cfg.material_name)  # type: ignore
        if material is None:
            material = agx.Material(self.cfg.material_name)
        return material

    def _create_height_field(self) -> agxCollide.HeightField:
        nx, ny = self.cfg.num_elements_x, self.cfg.num_elements_y
        sx = (nx - 1) * self.cfg.element_size
        sy = (ny - 1) * self.cfg.element_size

        height_field = agxCollide.HeightField(nx, ny, sx, sy)
        height_field.setDynamic(False)
        return height_field

    def _build_geometry(self, height_field: agxCollide.HeightField) -> agxCollide.Geometry:
        geometry = agxCollide.Geometry(height_field)
        geometry.setName(self.cfg.name)
        geometry.setMaterial(self._mat)
        return geometry

    def _create_visual(self) -> None:
        node = agxOSG.createVisual(self._geometry, root())
        r, g, b = self.cfg.color
        agxOSG.setDiffuseColor(node, agx.Vec4f(r, g, b, 1.0))

    def reset(self):
        if self.cfg.regenerate_each_episode:
            heights, position_xy = self.build_heightfield_data()
            self._geometry.setPosition(agx.Vec3(position_xy[0], position_xy[1], 0.0))
            self.set_heights(heights)

    def _create_heights_vector(self) -> agx.RealVector:
        heights = agx.RealVector()
        nx, ny = self.resolution
        heights.resize(nx * ny)
        return heights

    def _set_heights_from_vector(self, heights: agx.RealVector) -> None:
        self._height_field.setHeights(heights, False)

    def get_material(self, variant: TerrainMaterialVariant) -> agx.Material:
        if variant != "terrain":
            raise ValueError("RigidTerrain only exposes the 'terrain' material variant.")
        return self._mat

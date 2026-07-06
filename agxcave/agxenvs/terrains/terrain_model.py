# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

import logging
from typing import TYPE_CHECKING, Any, Optional, ClassVar, Mapping
import numpy as np
import artificial_terrains as at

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


class TerrainBase:
    np_rng: np.random.Generator

    def __init__(
        self,
        cfg: "TerrainBaseCfg",
        osg_root: Any = None,
        sim: Any = None,
        seed: Optional[None | int] = None,
    ) -> None:
        self.cfg = cfg
        self.sim = sim or simulation()
        self.osg_root = osg_root
        self.np_rng = np.random.default_rng(seed)

    def reset(self):
        raise NotImplementedError

    @property
    def resolution(self) -> tuple[int, int]:
        return self.cfg.num_elements_x, self.cfg.num_elements_y

    @property
    def size(self) -> tuple[float, float]:
        # AGX heightfields/terrains span intervals between samples.
        nx, ny = self.resolution
        return (nx - 1) * self.cfg.element_size, (ny - 1) * self.cfg.element_size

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
        expected_shape = self.resolution
        if heights.shape != expected_shape:
            npz_nx, npz_ny = heights.shape
            raise ValueError(
                "Terrain heights shape mismatch: "
                f"got {heights.shape}, expected terrain shape {expected_shape}. "
                f"Set TerrainModelCfg(num_elements_x={npz_nx}, num_elements_y={npz_ny})."
            )

        x_min, x_max, y_min, y_max = extent
        extent_size = np.array([x_max - x_min, y_max - y_min], dtype=np.float64)
        expected_size = np.array(self.size, dtype=np.float64)
        if not np.allclose(extent_size, expected_size):
            nx, _ = heights.shape
            np_elem_size_x = extent_size[0] / max(nx - 1, 1)
            raise ValueError(
                "Terrain extent size mismatch: "
                f"got {extent_size.tolist()}, expected terrain size {expected_size.tolist()}. "
                f"Set TerrainModelCfg(element_size={np_elem_size_x:.6g}) "
                f"(current element_size={self.cfg.element_size:.6g})."
            )


class DeformableTerrain(TerrainBase):
    _MATERIAL_MAP: ClassVar[Mapping[TerrainMaterialVariant, int]] = {
        "terrain": agxTerrain.Terrain.MaterialType_TERRAIN,
        "particle": agxTerrain.Terrain.MaterialType_PARTICLE,
    }

    terrain: agxTerrain.Terrain
    _renderer: agxOSG.TerrainVoxelRenderer
    _initial_heights: np.ndarray
    np_rng: np.random.Generator

    def __init__(
        self,
        cfg: "DeformableTerrainCfg",
        osg_root: Any = None,
        sim: Any = None,
        seed: Optional[None | int] = None,
    ) -> None:
        super().__init__(cfg, osg_root, sim, seed)
        self.terrain: agxTerrain.Terrain = agxTerrain.Terrain(
            cfg.num_elements_x, cfg.num_elements_y, cfg.element_size, cfg.max_depth
        )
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

    def set_heights(self, new_heights: np.ndarray):
        heights: agx.RealVector = self.terrain.getResizedHeightField(1, 1)  # type: ignore
        np_heights = wrap_vector_as_numpy_array(heights, np.float64)
        np_heights[:] = new_heights[:]
        self.terrain.setHeights(heights, flipY=False, resetCompaction=True)

    def get_material(self, variant: TerrainMaterialVariant) -> agx.Material:
        try:
            mat_type = self._MATERIAL_MAP[variant]
        except KeyError as e:
            allowed = ", ".join(self._MATERIAL_MAP)
            raise ValueError(f"Unknown variant {variant!r}; choose one of {allowed}") from e

        return self.terrain.getMaterial(mat_type)  # type: ignore


class RigidTerrain(TerrainBase):
    body: agx.RigidBody
    geometry: agxCollide.Geometry

    def __init__(
        self,
        cfg: "RigidTerrainCfg",
        osg_root: Any = None,
        sim: Any = None,
        seed: Optional[None | int] = None,
    ) -> None:
        super().__init__(cfg, osg_root, sim, seed)

        self._mat = self._get_or_create_material()
        self.body = self._build_body()
        self.sim.add(self.body)
        self._create_visual()

    def _get_or_create_material(self) -> agx.Material:
        mm: agxSDK.MaterialManager = self.sim.getMaterialManager()
        material: agx.Material = mm.getMaterial(self.cfg.material_name)  # type: ignore
        if material is None:
            material = agx.Material(self.cfg.material_name)
        return material

    def _build_body(self) -> agx.RigidBody:
        heights, position_xy = self.build_heightfield_data()
        sx, sy = self.size
        nx, ny = self.resolution

        height_field = agxCollide.HeightField(nx, ny, sx, sy)
        height_field.setDynamic(False)
        for i in range(nx):
            for j in range(ny):
                height_field.setHeight(i, j, float(heights[i, j]))

        self.geometry = agxCollide.Geometry(height_field)
        body = agx.RigidBody(self.geometry)
        body.setName(self.cfg.name)
        body.setMotionControl(agx.RigidBody.STATIC)
        body.setPosition(agx.Vec3(float(position_xy[0]), float(position_xy[1]), 0.0))
        self.geometry.setMaterial(self._mat)
        return body

    def _create_visual(self) -> None:
        node = agxOSG.createVisual(self.body, self.osg_root or root())
        r, g, b = self.cfg.color
        agxOSG.setDiffuseColor(node, agx.Vec4f(r, g, b, 1.0))

    def reset(self):
        if self.cfg.regenerate_each_episode:
            self.sim.remove(self.body)
            self.body = self._build_body()
            self.sim.add(self.body)
            self._create_visual()

    def get_material(self, variant: TerrainMaterialVariant) -> agx.Material:
        if variant != "terrain":
            raise ValueError("RigidTerrain only exposes the 'terrain' material variant.")
        return self._mat


# Backwards-compatible name used by existing terrain configs.
TerrainModel = DeformableTerrain

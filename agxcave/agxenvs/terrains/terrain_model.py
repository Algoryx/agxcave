# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

import logging
from typing import Any, Optional, ClassVar, Mapping
import numpy as np

import agx
import agxOSG
import agxTerrain

from agxPythonModules.utils.numpy_utils import wrap_vector_as_numpy_array
from agxPythonModules.utils.environment import simulation, root

from agxcave.agxenvs.scene.materials.contact_material_cfg import TerrainMaterialVariant
from .heightfield import build_height_fn
from .terrain_model_cfg import TerrainModelCfg

log = logging.getLogger(__name__)


class TerrainModel:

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
        cfg: TerrainModelCfg,
        osg_root: Any = None,
        sim: Any = None,
        seed: Optional[None | int] = None,
    ) -> None:
        self.cfg = cfg
        self.sim = sim or simulation()
        self.osg_root = osg_root
        self.terrain: agxTerrain.Terrain = agxTerrain.Terrain(
            cfg.num_elements_x, cfg.num_elements_y, cfg.element_size, cfg.max_depth
        )
        sim.add(self.terrain)

        # initialize and cache heights from func and load terrain material
        if self.cfg.regenerate and self.cfg.artificial_terrains_cfg:
            # Do nothing, a new terrain will be generated each reset
            # Thus, we don't need to store any initial heightfield
            pass
        else:
            self._initial_heights = self.init_heightfield()
        self.load_terrain_material(cfg.terrain_material)
        self.np_rng = np.random.default_rng(seed)

    def evaluate_artificial_terrain_config(self):
        import artificial_terrains as at

        # Get size and resolution
        rx, ry = self.terrain.getResolutionX(), self.terrain.getResolutionY()
        sx, sy = self.terrain.getSize().x(), self.terrain.getSize().y()  # type: ignore

        # Create base-config for Size (meters) and GridSize (number of points)
        base_cfg = [
            ('Size', [sx, sy]),
            ('GridSize', [rx, ry]),
        ]
        # Combine configs
        combined_cfg = base_cfg+self.cfg.artificial_terrains_cfg
        # Run artificial terrains
        at.run(combined_cfg, verbose=True)
        # Get resultant terrain
        terrain = at.get_terrain()

        return terrain

    def init_heightfield(self) -> np.ndarray:
        if self.cfg.artificial_terrains_cfg:
            terrain = self.evaluate_artificial_terrain_config()
            flat_array = terrain.array.flatten()
            self.set_heights(flat_array)

            # Update xy of agx.Terrain from artificial-terrain extent/position
            terrain_pos = self.terrain.getPosition()
            terrain_pos[:2] = terrain.position
            self.terrain.setPosition(terrain_pos)

            return flat_array
        else:
            heights = self._compute_heights()
            flat_heights = heights.flatten()
            self.set_heights(flat_heights)
            return flat_heights

    def _compute_heights(self) -> np.ndarray:
        rx, ry = self.terrain.getResolutionX(), self.terrain.getResolutionY()
        sx, sy = self.terrain.getSize().x(), self.terrain.getSize().y()  # type: ignore

        xs = np.linspace(-sx / 2, sx / 2, rx)
        ys = np.linspace(-sy / 2, sy / 2, ry)
        x_grid, y_grid = np.meshgrid(xs, ys, indexing="xy")
        f = build_height_fn(self.cfg.height_fn_cfg)
        heights = np.asarray(f(x_grid, y_grid), dtype=float)
        return heights

    def load_terrain_material(self, name: str):
        success = self.terrain.loadLibraryMaterial(name)  # type: ignore
        if not success:
            available = self.terrain.getAvailableLibraryMaterials()
            raise RuntimeError(
                f"Could not load terrain‐library material {name!r}. "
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

        if self.cfg.regenerate and self.cfg.artificial_terrains_cfg:
            terrain = self.evaluate_artificial_terrain_config()
            flat_array = terrain.array.flatten()
            self.set_heights(flat_array)

            # Update xy of agx.Terrain from artificial-terrain extent/position
            terrain_pos = self.terrain.getPosition()
            terrain_pos[:2] = terrain.position
            self.terrain.setPosition(terrain_pos)
        else:
            self.set_heights(self._initial_heights)

        if self.renderer:
            self.renderer.last(self.sim.getTimeStamp())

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

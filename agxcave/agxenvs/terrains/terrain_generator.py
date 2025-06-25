# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

import logging
from typing import Mapping, Type, Any, Optional
import numpy as np

import agx
import agxOSG

from agxPythonModules.agxGym.envs.models.terrains import (
    TerrainModel,
    GravelPile,
    LargePile,
    FlatTerrain,
    SlopeTerrain,
)
from agxPythonModules.utils.environment import simulation

from .heightfield_terrain import HeightFieldTerrain
from .terrain_generator_cfg import TerrainGeneratorCfg

log = logging.getLogger(__name__)

# Terrain modem map keyed by the cfg.type strings
_TERRAIN_MODELS: Mapping[str, Type[TerrainModel]] = {
    "gravel_pile": GravelPile,
    "large_pile": LargePile,
    "flat": FlatTerrain,
    "slope": SlopeTerrain,
    "heightfield": HeightFieldTerrain,
}


class TerrainGenerator:
    def __init__(
        self,
        cfg: TerrainGeneratorCfg,
        osg_root: Any = None,
        sim: Any = None,
        seed: Optional[None | int] = None,
    ) -> None:
        self.cfg = cfg
        self.sim = sim or simulation()
        self.osg_root = osg_root

        self.terrain: Optional[TerrainModel] = None
        self.renderer: Optional[agxOSG.TerrainVoxelRenderer] = None
        self._initial_heights: Optional[np.ndarray] = None

        self.np_rng = np.random.default_rng(seed)

    def reset(self) -> None:
        if self.terrain is None:
            raise RuntimeError("reset() called before terrain was generated")

        self.terrain.reset(self.np_rng)

        if self.renderer:
            self.renderer.last(self.sim.getTimeStamp())

    def generate(self) -> TerrainModel:
        gen = self.cfg.terrain_generator

        try:
            cls = _TERRAIN_MODELS[gen.type]
        except KeyError as exc:
            raise ValueError(f"Unknown terrain model: {gen.type!r}") from exc
        # Ignore 'type' attribute
        params = {k: v for k, v in vars(gen).items() if k != "type"}
        terr = cls(**params)

        self.terrain = terr
        self.sim.add(terr)

        if self.osg_root:
            self.renderer = terr.create_or_get_renderer(self.osg_root)
            self.renderer.setRenderCompaction(self.cfg.render_compaction)
            self.renderer.setRenderHeights(self.cfg.render_heights, agx.RangeReal(-1.25, 1.25))
            self.sim.add(self.renderer)

        return terr

# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

import math
import logging
from typing import Callable, Mapping, Type, Any, Optional
import numpy as np

import agxCollide
import agxTerrain
import agxOSG
import agx

from agxPythonModules.agxGym.envs.models.terrains import (
    TerrainModel,
    GravelPile,
    LargePile,
    FlatTerrain,
    SlopeTerrain,
)
from agxPythonModules.utils.environment import simulation
from agxPythonModules.utils.numpy_utils import wrap_vector_as_numpy_array

from .terrain_generator_cfg import (
    TerrainGeneratorCfg,
    HeightFieldCfg,
    GravelPileCfg,
    LargePileCfg,
    FlatTerrainCfg,
    SlopeTerrainCfg,
    FlatFnCfg,
    GaussianFnCfg,
    SinusoidFnCfg,
    RadialFnCfg,
)
from .heighfield_cfg import BaseHeightFnCfg

log = logging.getLogger(__name__)

# Terrain modem map keyed by the cfg.type strings
_TERRAIN_MODELS: Mapping[str, Type[TerrainModel]] = {
    "gravel_pile": GravelPile,
    "large_pile": LargePile,
    "flat": FlatTerrain,
    "slope": SlopeTerrain,
}


def build_height_fn(cfg: BaseHeightFnCfg) -> Callable[[float, float], float]:
    """
    Given either a HeightFnCfg subclass *or* an instance, return f(x,y) -> z.
    """

    match cfg:
        case FlatFnCfg():
            return lambda x, y: 0.0

        case GaussianFnCfg(amplitude=A, sigma_x=sx, sigma_y=sy, center=(cx, cy)):

            def gaussian(x: float, y: float) -> float:
                dx = x - cx
                dy = y - cy
                return A * math.exp(
                    -((dx * dx) / (2 * sx * sx) + (dy * dy) / (2 * sy * sy))
                )

            return gaussian

        case SinusoidFnCfg(amplitude=A, freq_x=fx, freq_y=fy):
            return lambda x, y: A * 0.5 * (math.sin(fx * x) + math.sin(fy * y))

        case RadialFnCfg(amplitude=A, R=R, deltaR=dR, n=n, offset_x=ox):

            def fn(x: float, y: float) -> float:
                r = math.hypot(x, y)
                return A * max(0.0, ((R + ox) - r) / dR) ** n

            return fn

        case _:
            raise ValueError(f"Unsupported height-fn config: {cfg!r}")


class TerrainGenerator:
    def __init__(
        self, cfg: TerrainGeneratorCfg, osg_root: Any = None, sim: Any = None
    ) -> None:
        self.cfg = cfg
        self.sim = sim or simulation()
        self.osg_root = osg_root

        self.terrain: Optional[agxTerrain.Terrain] = None
        self.renderer: Optional[agxOSG.TerrainVoxelRenderer] = None
        self._initial_heights: Optional[np.ndarray] = None

    def reset(self) -> None:
        if self.terrain is None:
            raise RuntimeError("reset() called before terrain was generated")

        gen = self.cfg.terrain_generator

        if isinstance(gen, HeightFieldCfg):
            # restore exactly what you cached at generation time:
            if self._initial_heights is None:
                raise RuntimeError(
                    "No initial heights stored; cannot reset heightfield."
                )
            hf = self.terrain.getResizedHeightField(1, 1)  # type: ignore[attr-defined]
            arr = wrap_vector_as_numpy_array(hf, np.float64)
            arr[:] = self._initial_heights
            self.terrain.setHeights(hf, resetCompaction=True)
        elif isinstance(self.terrain, TerrainModel):
            self.terrain.reset()
        else:
            raise RuntimeError(f"Unknown terrain type: {type(self.terrain).__name__!r}")

        if self.renderer:
            self.renderer.last(self.sim.getTimeStamp())

    def generate(self) -> agxTerrain.Terrain | TerrainModel:
        gen = self.cfg.terrain_generator

        # 1) Heightfield
        if isinstance(gen, HeightFieldCfg):
            terr = self._build_heightfield(gen)

        # 2) Procedural
        elif isinstance(
            gen, (GravelPileCfg, LargePileCfg, FlatTerrainCfg, SlopeTerrainCfg)
        ):
            try:
                cls = _TERRAIN_MODELS[gen.type]
            except KeyError as exc:
                raise ValueError(f"Unknown procedural type: {gen.type!r}") from exc
            # Ignore 'type' attribute
            params = {k: v for k, v in vars(gen).items() if k != "type"}
            terr = cls(**params)

        else:
            raise ValueError(f"Unsupported terrain_generator: {type(gen).__name__}")

        # add to sim
        self.terrain = terr
        self.sim.add(terr)

        # attach (or reuse) OSG renderer
        if self.osg_root:
            if isinstance(terr, TerrainModel):
                self.renderer = terr.create_or_get_renderer(self.osg_root)
                self.sim.add(self.renderer)
            else:
                r = agxOSG.TerrainVoxelRenderer(terr, self.osg_root)
                # your preferred defaults:
                r.setRenderHeights(False)
                r.setRenderSoilParticlesMesh(True)
                r.setRenderCompaction(True, agx.RangeReal(0.85, 1.15))
                self.sim.add(r)
                self.renderer = r

        return terr

    def _build_heightfield(self, gen: HeightFieldCfg) -> agxTerrain.Terrain:
        # 1) make raw HeightField
        rx, ry = gen.resolution
        sx, sy = gen.size
        hf = agxCollide.HeightField(rx, ry, sx, sy)

        # 2) fill heights
        xs = np.linspace(-sx / 2, sx / 2, rx)
        ys = np.linspace(-sy / 2, sy / 2, ry)
        f = build_height_fn(gen.height_fn)
        for i, x in enumerate(xs):
            for j, y in enumerate(ys):
                hf.setHeight(i, j, f(x, y))  # type: ignore

        # 3) wrap as agxTerrain.Terrain
        terr = agxTerrain.Terrain.createFromHeightField(hf, gen.base_height)
        self._configure_material(terr, gen.library_material)
        self._compact_field(terr)

        rf = terr.getResizedHeightField(1, 1)  # type: ignore[attr-defined]
        self._initial_heights = wrap_vector_as_numpy_array(rf, np.float64).copy()

        return terr

    def _build_procedural(
        self, gen: GravelPileCfg | LargePileCfg | FlatTerrainCfg | SlopeTerrainCfg
    ) -> TerrainModel:
        ctor = _TERRAIN_MODELS[gen.type]
        params = {k: v for k, v in vars(gen).items() if k != "type"}
        return ctor(**params)

    # TODO We might want to have this configurable and not hardcoded.
    def _configure_material(self, terr: agxTerrain.Terrain, mat: str) -> None:
        terr.loadLibraryMaterial(mat)
        cp = terr.getTerrainMaterial().getCompactionProperties()
        cp.setAngleOfReposeCompactionRate(25.0)
        props = terr.getProperties()
        props.setAvalancheDecayFraction(0.05)
        props.setAvalancheMaxHeightGrowth(0.01)
        props.setMaximumParticleActivationVolume(1.0)
        props.setPenetrationForceVelocityScaling(2.5)

    def _compact_field(self, terr: agxTerrain.Terrain) -> None:
        grid = terr.getTerrainGridControl()
        for i in range(terr.getResolutionX()):
            for j in range(terr.getResolutionY()):
                idx = agx.Vec2i(i, j)
                z = grid.findSurfaceIndex(idx)
                while z > 0:
                    grid.setCompaction(idx, z, 1.1)
                    z -= 1

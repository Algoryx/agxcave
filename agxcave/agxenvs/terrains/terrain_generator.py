# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

import math
import agxCollide
import agxTerrain
import agxOSG
import agx
import agxPythonModules.agxGym.envs.models.terrains as terrain_module

from agxcave.agxenvs.sim.tools import sim as default_sim

from .terrain_generator_cfg import *

# map generator‐type → class
_GENERATORS = {
    "gravel_pile": terrain_module.GravelPile,
    "large_pile":  terrain_module.LargePile,
    "flat":        terrain_module.FlatTerrain,
    "slope":       terrain_module.SlopeTerrain,
}

def build_height_fn(cfg):
    """Given one of the HeightFnCfg’s, return f(x,y)->z."""
    if isinstance(cfg, FlatFnCfg):
        return lambda x, y: 0.0

    if isinstance(cfg, GaussianFnCfg):
        A, sx, sy = cfg.amplitude, cfg.sigma_x, cfg.sigma_y
        cx, cy = cfg.center
        def fn(x, y):
            return A * math.exp(-((x-cx)**2/(2*sx**2) + (y-cy)**2/(2*sy**2)))
        return fn

    if isinstance(cfg, SinusoidFnCfg):
        A, fx, fy = cfg.amplitude, cfg.freq_x, cfg.freq_y
        return lambda x, y: A * (math.sin(fx*x) + math.sin(fy*y)) / 2.0

    if isinstance(cfg, RadialFnCfg):
        A, R, dR, n, ox = cfg.amplitude, cfg.R, cfg.deltaR, cfg.n, cfg.offset_x
        def fn(x, y):
            # copy your heightFunction2 logic with parameters
            xx, yy = x/(cfg.R*0 + cfg.R), y/(cfg.R*0 + cfg.R)  # just example
            # ... implement the same radial profile ...
            r = (xx**2 + yy**2)**0.2
            # (you’d fill in the full code here using A,R,dR,n,ox)
            return A * max(0.0, 1 - r)  # placeholder
        return fn

    raise ValueError(f"Unsupported height_fn type: {cfg.type}")


class TerrainGenerator:
    def __init__(self, cfg: TerrainGeneratorCfg, osg_root=None, sim=None):
        self.cfg      = cfg
        self.sim      = sim      or default_sim()
        self.osg_root = osg_root

    def generate(self):
        gen = self.cfg.terrain_generator
        if not isinstance(gen, (HeightFieldCfg, GravelPileCfg, LargePileCfg, FlatTerrainCfg, SlopeTerrainCfg)):
            raise ValueError("terrain_generator must be one of the supported generator configs")

        # --- HeightField case: build raw HeightField + AGX Terrain ---
        if isinstance(gen, HeightFieldCfg):
            # 1) create the raw HF
            res_x, res_y = gen.resolution
            size_x, size_y = gen.size
            hf = agxCollide.HeightField(res_x, res_y, size_x, size_y)

            f = build_height_fn(gen.height_fn)
            for i in range(res_x):
                x = (i/(res_x-1) - 0.5) * size_x
                for j in range(res_y):
                    y = (j/(res_y-1) - 0.5) * size_y
                    hf.setHeight(i, j, f(x, y))

            # 2) turn into an agxTerrain.Terrain
            terr = agxTerrain.Terrain.createFromHeightField(hf, gen.base_height)

            # 3) material & compaction (port of your _setup_material)
            terr.loadLibraryMaterial(gen.library_material)
            cp = terr.getTerrainMaterial().getCompactionProperties()
            cp.setAngleOfReposeCompactionRate(25.0)
            props = terr.getProperties()
            props.setAvalancheDecayFraction(0.05)
            props.setAvalancheMaxHeightGrowth(0.01)
            props.setMaximumParticleActivationVolume(1.0)
            props.setPenetrationForceVelocityScaling(2.5)
            grid = terr.getTerrainGridControl()
            for i in range(terr.getResolutionX()):
                for j in range(terr.getResolutionY()):
                    idx = agx.Vec2i(i, j)
                    z   = grid.findSurfaceIndex(idx)
                    while z > 0:
                        grid.setCompaction(idx, z, 1.1)
                        z -= 1

            # 4) add physics
            self.sim.add(terr)

            # 5) voxel renderer
            if self.osg_root:
                r = agxOSG.TerrainVoxelRenderer(terr, self.osg_root)
                # Enaple  height‐dependent coloring 
                # r.setRenderHeights(True, agx.RangeReal(-1.25, 1.25))
                # disable height‐dependent coloring
                r.setRenderHeights(False)
                r.setRenderSoilParticlesMesh(True)
                r.setRenderCompaction(True, agx.RangeReal(0.85, 1.15))
                self.sim.add(r)
            return terr

        # --- Other procedural terrains ---
        cls    = _GENERATORS[gen.type]
        params = {k: v for k, v in gen.__dict__.items() if k != "type"}
        terrain = cls(**params)

        # add physics body (TerrainModel is a subclass of agxTerrain.Terrain)
        self.sim.add(terrain)

        # attach its renderer
        if self.osg_root:
            renderer = terrain.create_or_get_renderer(self.osg_root)
            self.sim.add(renderer)

        return terrain

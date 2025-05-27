# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from __future__ import annotations

from dataclasses import MISSING
from agxcave.agxenvs.utils.configclass import configclass

from .heighfield_cfg import *

HeightFnCfg = FlatFnCfg | GaussianFnCfg | SinusoidFnCfg | RadialFnCfg


@configclass
class HeightFieldCfg:
    type: str                    = "heightfield"
    resolution: tuple[int, int]  = (200, 200)
    size:       tuple[float, float] = (50.0, 50.0)
    base_height: float           = 5.0
    visual:      bool            = True
    static:      bool            = True
    library_material: str        = "GRAVEL_1"
    height_fn: HeightFnCfg = MISSING

@configclass
class GravelPileCfg:
    type: str = "gravel_pile"
    terrain_size: float = 25.0
    element_size: float = 0.22
    terrain_material: str = "GRAVEL_1"
    pile_length: float = 5.5
    pile_top: float = 2.5
    pile_base: float = 7.2
    pile_height: float = 2.8

@configclass
class LargePileCfg:
    type: str = "large_pile"
    terrain_size: float = 25.0
    element_size: float = 0.11
    terrain_material: str = "GRAVEL_1"

@configclass
class FlatTerrainCfg:
    type: str = "flat"
    terrain_size_x: float = 25.0
    terrain_size_y: float = 25.0
    element_size: float = 0.11
    terrain_material: str = "GRAVEL_1"
    height: float = 0.0

@configclass
class SlopeTerrainCfg:
    type: str = "slope"
    terrain_size_x: float = 25.0
    terrain_size_y: float = 25.0
    element_size: float = 0.11
    terrain_material: str = "GRAVEL_1"

# ——— importer config for your scene ———

@configclass
class TerrainGeneratorCfg:

    terrain_type: str = "generator"
    
    # a generator _or_ an importer
    terrain_generator: HeightFieldCfg| GravelPileCfg| LargePileCfg| FlatTerrainCfg| SlopeTerrainCfg = MISSING


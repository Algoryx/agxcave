# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from __future__ import annotations

from typing import Literal
from dataclasses import MISSING
from agxcave.agxenvs.utils.configclass import configclass

from .heighfield_cfg import FlatFnCfg, GaussianFnCfg, SinusoidFnCfg, RadialFnCfg

HeightFnCfg = FlatFnCfg | GaussianFnCfg | SinusoidFnCfg | RadialFnCfg

TerrainMaterialLib = Literal[
    "dirt_1",
    "gravel_1",
    "sand_1",
    "grain_dry_loose",
    "wet_sand",
    "snow",
    "iron_pellets",
    "iron_ore_dry_loose",
    "regolith",
    "soil_loose",
    "limestone_dry_loose",
    "coal_dry_loose",
]

# ——— importer config for your scene ———


@configclass
class TerrainModelCfg:

    # ------- terain model -----
    terrain_material: TerrainMaterialLib = "dirt_1"
    height_fn_cfg: HeightFnCfg = MISSING

    # ----- rendering -----
    render_heights: bool = False
    render_compaction: bool = True

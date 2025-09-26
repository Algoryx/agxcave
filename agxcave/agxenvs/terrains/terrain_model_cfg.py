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


@configclass
class TerrainModelCfg:
    num_elements_x: int = 300
    num_elements_y: int = 300
    element_size: float = 0.1
    max_depth: float = 5.0

    # ------- terain model -----
    terrain_material: TerrainMaterialLib = "dirt_1"
    height_fn_cfg: HeightFnCfg = FlatFnCfg()

    # ----- rendering -----
    render_heights: bool = False
    render_compaction: bool = True
    render_particles: bool = True

    # load
    filename: str = None
    artificial_terrains_cfg: list = []
    regenerate: bool = False


@configclass
class TerrainBulkPropertiesCfg:
    # the bulk cohesion (Pa) of the bulk material.
    cohesion: float | None = None
    # the delta repose angle.
    delta_repose_angle: float | None = None
    # the bulk density (kg/m^3) of the bulk material.
    density: float | None = None
    # the dilatancy angle (rad) of the bulk material.
    dilatancy_angle: float | None = None
    # the internal friction angle (rad) of the bulk material.
    friction_angle: float | None = None
    # the maximum density (kg/m^3) of the bulk material.
    maximum_density: float | None = None
    # the bulk Poisson's ratio of the bulk material.
    poissons_ratio: float | None = None
    # the swell factor of the material, i.e how much the material will expand during excavation.
    swell_factor: float | None = None
    tangential_cohesion: float | None = None
    # the bulk Young's modulus (Pa) of the bulk material.
    youngs_modulus: float | None = None

from __future__ import annotations

from typing import Literal
from agxcave.agxenvs.utils.configclass import MISSING, configclass
from .heightfield_recipes_cfg import FlatCfg
from .heightfield_source_cfg import HeightfieldGeneratorCfg, HeightfieldSourceCfg
from .terrain_model import DeformableTerrain, RigidTerrain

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
class TerrainBaseCfg:
    class_type: type = MISSING
    name: str = "TerrainGeometry"  # Need to be exactly TerrainGeometry for SimulationView
    num_elements_x: int = 300
    num_elements_y: int = 300
    element_size: float = 0.1
    seed: int | None = None

    heightfield: HeightfieldSourceCfg = HeightfieldGeneratorCfg(recipe=FlatCfg())
    regenerate_each_episode: bool = False


@configclass
class DeformableTerrainCfg(TerrainBaseCfg):
    class_type: type = DeformableTerrain
    max_depth: float = 15.0

    # ------- terrain model -----
    terrain_material: TerrainMaterialLib = "dirt_1"

    # ----- rendering -----
    render_heights: bool = False
    render_compaction: bool = True
    debug_render_particles: bool = False


@configclass
class RigidTerrainCfg(TerrainBaseCfg):
    class_type: type = RigidTerrain
    material_name: str = "RigidTerrainMaterial"
    color: tuple[float, float, float] = (0.45, 0.55, 0.42)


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

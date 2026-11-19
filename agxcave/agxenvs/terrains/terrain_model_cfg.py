from __future__ import annotations

from pathlib import Path
from typing import Literal
from agxcave.agxenvs.utils.configclass import ConfigBase, MISSING, configclass
from .heightfield_recipes_cfg import FlatCfg
from .heightfield_source_cfg import HeightfieldGeneratorCfg, HeightfieldSourceCfg
from .terrain_model import DeformableTerrain, ParticleMaterialMode, ParticleUpsamplingMode, RigidTerrain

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
class TerrainBaseCfg(ConfigBase):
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
    soil_particle_size_scaling: float = 1.0
    """Positive finite multiplier of AGX's target soil-particle radius.

    Values below 1.0 target smaller particles without changing terrain grid
    spacing. The default preserves AGX's unscaled particle sizing.
    """

    # ----- rendering -----
    visual_material: str | None = str(Path(__file__).parent / "textures/sandy_gravel_02_1k.zip")
    """PBR material archive; defaults to the bundled gravel material. None uses a plain color."""
    visual_texture_scale: tuple[float, float] = (4.0, 4.0)
    visual_roughness: float = 1.0
    shader_diffuse_color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    render_heights: bool = False
    render_compaction: bool = True
    particle_material_mode: ParticleMaterialMode = ParticleMaterialMode.INHERIT_TERRAIN
    """GPU particle material source. Hydra overrides use DEFAULT or INHERIT_TERRAIN."""
    particle_upsampling_mode: ParticleUpsamplingMode = ParticleUpsamplingMode.DISABLED
    """Visual refinement: DISABLED, PARTICLE_BOUND or VOXEL_GRID. Does not change soil physics."""
    particle_upsampling_factor: int = 4
    """Target visual particles per physical particle when upsampling is enabled; 1 disables refinement. Uses agxRender's default CPU tier."""

    def validate(self) -> None:
        if self.particle_upsampling_factor < 1:
            raise ValueError("DeformableTerrainCfg.particle_upsampling_factor must be at least 1.")
        if not 0.0 <= self.visual_roughness <= 1.0:
            raise ValueError("DeformableTerrainCfg.visual_roughness must be between 0 and 1.")
        if len(self.shader_diffuse_color) != 3 or any(channel < 0.0 for channel in self.shader_diffuse_color):
            raise ValueError("DeformableTerrainCfg.shader_diffuse_color must contain three non-negative values.")


@configclass
class RigidTerrainCfg(TerrainBaseCfg):
    class_type: type = RigidTerrain
    material_name: str = "RigidTerrainMaterial"
    color: tuple[float, float, float] = (0.45, 0.55, 0.42)
    texture: str | None = None
    """Diffuse image path, resolved using AGX's resource search paths when relative."""
    texture_scale: tuple[float, float] = (1.0, 1.0)
    """Multipliers for the visual's U/V texture coordinates; textures repeat."""


@configclass
class TerrainBulkPropertiesCfg(ConfigBase):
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

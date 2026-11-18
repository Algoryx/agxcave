from __future__ import annotations

from math import isfinite
from typing import Literal
from agxcave.agxenvs.utils.configclass import ConfigBase, MISSING, configclass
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

    initial_compaction: float = 1.0
    """Positive finite initial density ratio relative to the material's bank state.

    Values below 1.0 author looser soil without changing the material preset.
    Reapplied after each height reset; compaction can evolve normally during an
    episode. Initialization preserves heights, so changing density changes the
    initial soil mass rather than simulating a mass-conserving raking operation.
    """

    initial_compaction_depth: float | None = None
    """Depth in metres below the surface to initialize, at voxel resolution.

    None applies the compaction through the whole terrain depth. A positive
    depth applies it only to a surface layer, leaving deeper soil nominal.
    """

    reset_avalanche_mode: Literal["full", "guarded_sand"] = "full"
    """Reset avalanche queue policy; normal runtime avalanching is unchanged.

    ``full`` preserves the original forced whole-terrain scan. ``guarded_sand``
    can queue only stale repose thresholds on stable homogeneous sand_1 with
    initial compaction 0.85 in the top 0.10 m and nominal deeper soil. Unsupported
    profiles, materials, authored slopes and potentially unstable surfaces use
    the full scan. The first reset may still refresh every column.
    """

    # ----- rendering -----
    visual_roughness: float = 1.0
    visual_specular_color: tuple[float, float, float] = (0.0, 0.0, 0.0)
    shader_diffuse_color: tuple[float, float, float] = (2.0, 2.0, 2.0)
    visual_gamma: float = 1.0
    render_heights: bool = False
    render_compaction: bool = True
    debug_render_particles: bool = False

    def validate(self) -> None:
        if self.reset_avalanche_mode not in ("full", "guarded_sand"):
            raise ValueError("DeformableTerrainCfg.reset_avalanche_mode must be 'full' or 'guarded_sand'.")
        if not isfinite(self.initial_compaction) or self.initial_compaction <= 0.0:
            raise ValueError("DeformableTerrainCfg.initial_compaction must be positive and finite.")
        if self.initial_compaction_depth is not None and (
            not isfinite(self.initial_compaction_depth) or not 0.0 < self.initial_compaction_depth <= self.max_depth
        ):
            raise ValueError(
                "DeformableTerrainCfg.initial_compaction_depth must be positive, finite and no greater than max_depth."
            )
        if not isfinite(self.soil_particle_size_scaling) or self.soil_particle_size_scaling <= 0.0:
            raise ValueError("DeformableTerrainCfg.soil_particle_size_scaling must be positive and finite.")
        if not 0.0 <= self.visual_roughness <= 1.0:
            raise ValueError("DeformableTerrainCfg.visual_roughness must be between 0 and 1.")
        if len(self.visual_specular_color) != 3 or any(
            channel < 0.0 or channel > 1.0 for channel in self.visual_specular_color
        ):
            raise ValueError("DeformableTerrainCfg.visual_specular_color must contain three values between 0 and 1.")
        if self.visual_gamma <= 0.0:
            raise ValueError("DeformableTerrainCfg.visual_gamma must be greater than 0.")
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

# Terrain configuration

This project uses [**artificial_terrains**](https://github.com/erikwallin86/artificial_terrains), a Python library and script for generating procedural terrains (heightfields).

A detailed description of the framework can be found in the accompanying paper:
- **Paper**: [A modular and extensible library for parameterized terrain generation](https://arxiv.org/pdf/2506.19751)
- **Repository**: [github.com/erikwallin86/artificial_terrains](https://github.com/erikwallin86/artificial_terrains)

## Examples
The package comes with a collection of example terrain configurations that can be imported and used directly:
They also serve as a starting point for creating your own configurations.

```python
import artificial_terrains as at
from artificial_terrains.examples import FLAT_IN_CENTER, SPLIT_AND_STACK

# Run a terrain pipeline from an example
at.run(FLAT_IN_CENTER, verbose=True)

terrain = at.get_terrain()
```


## Usage within a terrain model

`RigidTerrainCfg` and `DeformableTerrainCfg` accept a `heightfield` configuration. Use
`HeightfieldGeneratorCfg` with a `HeightfieldRecipeCfg` to generate height data through
`artificial_terrains`.

```python
from agxcave.agxenvs.terrains import (
    DeformableTerrainCfg,
    HeightfieldGeneratorCfg,
    ParticleMaterialMode,
    ParticleUpsamplingMode,
)
from agxcave.agxenvs.terrains.heightfield_recipes_cfg import FlatCfg

terrain = DeformableTerrainCfg(
    terrain_material="sand_1",
    visual_roughness=1.0,
    shader_diffuse_color=(1.0, 1.0, 1.0),
    particle_material_mode=ParticleMaterialMode.INHERIT_TERRAIN,
    particle_upsampling_mode=ParticleUpsamplingMode.DISABLED,
    render_heights=False,
    render_compaction=True,
    num_elements_x=300,
    num_elements_y=300,
    element_size=0.1,
    heightfield=HeightfieldGeneratorCfg(recipe=FlatCfg()),
    regenerate_each_episode=True,
)
```

`visual_material` selects the PBR material archive; the default is bundled with the
package. `visual_texture_scale` controls texture repetition, `visual_roughness`
controls the surface roughness, and `shader_diffuse_color` applies a base-color tint
in agxRender. These settings affect appearance independently of the physical
`terrain_material`. `visual_specular_color`, `visual_gamma` and
`debug_render_particles` have been removed.

GPU soil particles inherit the terrain material by default. Set
`particle_material_mode=ParticleMaterialMode.DEFAULT` to use the renderer's default
particle material instead. Visual upsampling is disabled by default; optional
`PARTICLE_BOUND` and `VOXEL_GRID` modes use `particle_upsampling_factor` to control
refinement without changing physical particles or their collisions.

Hydra overrides use enum names, for example:

```text
env.scene.terrain.particle_material_mode=INHERIT_TERRAIN
env.scene.terrain.particle_upsampling_mode=DISABLED
```

`regenerate_each_episode` determines whether the terrain is regenerated each episode or reused.
The renderer is created during terrain initialization and reused across resets.

### Excavator scenes

Excavator tasks share lighting and the bundled `minedump_flats_2k.hdr` background
through `ExcavatorSceneCfg` in `agxcave/agxtasks/excavator/scene_cfg.py`. The sun
direction matches the sun in that background. Fog and bloom are disabled; screen
space global illumination and reflections are enabled. General render controls
belong to `SceneDecoratorCfg`. agxRender always uses shaders; the legacy
`enable_shaders` switch has been removed.

Each task keeps its own `DeformableTerrainCfg`, using physical `sand_1`, the bundled
sand visual material and a texture scale of `(8.0, 8.0)`. Low peripheral hills are
added with `AndMountainsInHorizonCfg`, which uses the native Donut recipe and
preserves the preceding terrain recipe. These hills change the outer heightfield;
they are not a separate visual backdrop. Particle upsampling remains disabled.

The base Komatsu model's paint, window tint, steel and undercarriage finishes are
configured in `agxcave/agxenvs/assets/KomatsuExcavator/openPLX/visual_materials.openplx`
and assigned in `excavatorPC138US.openplx`. Weathering uses existing mesh UVs;
unmapped painted meshes use a plain material. Window glass uses transparency and
tint; transmission and refraction are not configured by these materials.
The custom track shoes use `Excavator_shoe.mtl` with separate link and pad materials.

## Installation and use
The package is included in the requirements file (`agxcave/pyproject.toml`).
It can also be installed directly via:
```bash
uv pip install artificial_terrains
```

Alternatively, to use the script interface you can clone the repository and run:
```bash
uv run generate_terrain.py ...
```
or, for rendering using blender
```
blender --python generate_terrain.py ...
```

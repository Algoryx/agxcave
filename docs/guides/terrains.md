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
terrain = DeformableTerrainCfg(
    terrain_material="sand_1",
    visual_roughness=1.0,
    visual_specular_color=(0.0, 0.0, 0.0),
    shader_diffuse_color=(2.0, 2.0, 2.0),
    visual_gamma=0.67,
    render_heights=False,
    render_compaction=True,
    num_elements_x=300,
    num_elements_y=300,
    element_size=0.1,
    heightfield=HeightfieldGeneratorCfg(recipe=FlatCfg()),
    regenerate_each_episode=True,
)
```

`visual_roughness`, `visual_specular_color`, and `visual_gamma` configure the rendered terrain surface.
`shader_diffuse_color` is an HDR input applied only under `--useShaders`, before the shader's tone mapping. The
defaults are calibrated to preserve the terrain texture's brightness and contrast while producing a matte surface,
matching the non-shader terrain more closely without changing the physical terrain material.

`regenerate_each_episode` determines whether the terrain is regenerated each episode or reused.

## Installation and use
The package is included in the requirements file (`agxcave/pyproject.toml`).
It can also be installed directly via:
```bash
python -m pip install artificial_terrains
```

Alternatively, to use the script interface you can clone the repository and run:
```
python generate_terrain.py ...
```
or, for rendering using blender
```
blender --python generate_terrain.py ...
```

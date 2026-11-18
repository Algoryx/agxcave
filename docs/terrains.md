## Terrains

This project uses [**artificial_terrains**](https://github.com/erikwallin86/artificial_terrains), a Python library and script for generating procedural terrains (heightfields).

A detailed description of the framework can be found in the accompanying paper:
- **Paper**: [A modular and extensible library for parameterized terrain generation](https://arxiv.org/pdf/2506.19751)
- **Repository**: [github.com/erikwallin86/artificial_terrains](https://github.com/erikwallin86/artificial_terrains)

### Examples
The package comes with a collection of example terrain configurations that can be imported and used directly:
They also serve as a starting point for creating your own configurations.

```python
import artificial_terrains as at
from artificial_terrains.examples import FLAT_IN_CENTER, SPLIT_AND_STACK

# Run a terrain pipeline from an example
at.run(FLAT_IN_CENTER, verbose=True)

terrain = at.get_terrain()
```


### Usage within a terrain model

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

### Initial soil state and particle sizing

Deformable terrain exposes the following optional physical settings:

| Field | Default | Behavior |
| --- | --- | --- |
| `initial_compaction` | `1.0` | Density ratio relative to the material's nominal state; values below one initialize looser soil. |
| `initial_compaction_depth` | `None` | Apply compaction through the whole soil depth, or specify a positive surface-layer depth in metres. |
| `soil_particle_size_scaling` | `1.0` | Scale AGX's target particle radius independently of terrain grid spacing. |

The defaults preserve nominal compaction and unscaled particles. The current
guarded reset prototype supports compaction `0.85` over the top `0.10 m`.

Initial compaction is applied at construction and after each height reset;
compaction then evolves normally during the episode. Surface-layer depth is
resolved to whole native voxels, including the voxel containing its boundary,
so a `0.10 m` layer has a coarser boundary on an `0.08 m` grid than an `0.02 m`
grid. Deeper voxels retain nominal compaction. Heights stay unchanged while
initial density changes, so this changes initial solid mass. It authors an
initial soil state rather than simulating a mass-conserving loosening process.

Particle scaling sets a target used by native dynamic resizing; individual
particle radii can vary. It does not change the heightfield resolution, element
size or initial solid mass. Both compaction and particle scaling must be positive
and finite; an explicit layer depth must be positive, finite and no greater
than `max_depth`. The terrain validates these values before native construction.

### Guarded avalanche resets

Deformable terrain defaults to `reset_avalanche_mode="full"`, which forces the
original whole-terrain avalanche scan at each reset. Explicitly selecting
`"guarded_sand"` reduces repeated-reset work for the supported soil profile
without disabling runtime avalanching. No task opts in by default on this branch.

The guarded mode currently supports homogeneous `sand_1`, initial compaction
`0.85` in the top `0.10` m and nominal deeper soil. It checks all eight-neighbor
slopes against a conservative material threshold and refreshes stale cached
repose thresholds through AGX's avalanche queue. Unsupported profiles/materials,
authored slope overrides and potentially unstable surfaces retain the full scan.
The first reset may still refresh every column; subsequent resets benefit most.

`terrain.last_reset_avalanche` records the actual mode, reason and number of
queued columns (`None` for full scans). This reports queued work, not whether
that work has completed or whether terrain has settled. Terrain currently does
not participate in the shared reset-relaxation convergence checks; integration
with that lifecycle remains review work. Explicitly select `"full"` to use the
original policy.

```python
terrain_cfg.reset_avalanche_mode = "guarded_sand"
terrain_cfg.terrain_material = "sand_1"
terrain_cfg.initial_compaction = 0.85
terrain_cfg.initial_compaction_depth = 0.10
```

### Installation and use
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

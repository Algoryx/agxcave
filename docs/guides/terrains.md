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

An explicit terrain `seed` selects its own repeatable stream. When unset, the
terrain derives a private seed from the environment's NumPy stream at construction;
seed the environment before building the scene for reproducibility. Episode
resets advance the terrain stream. This applies to the shared terrain model,
including rigid and deformable terrain, rather than only one noise recipe.
See [SB3 random seeds](stable_baselines3.md#sb3-random-seeds) for worker behavior.

### Optional flat center

Append `AndFlatInCenterCfg` to a procedural recipe to flatten its center after
the preceding steps, including any curriculum difficulty scaling:

```python
from agxcave.agxenvs.terrains.heightfield_recipes_cfg import AndFlatInCenterCfg
from agxcave.agxenvs.terrains.heightfield_source_cfg import HeightfieldGeneratorCfg

heightfield = HeightfieldGeneratorCfg(
    recipe=my_rough_recipe + AndFlatInCenterCfg(width=0.8, transition_width=0.25, randomize_orientation=False),
)
```

The example uses a horizontal square center at z=0 and a cubic blend across
`transition_width` metres on each side. Grid sampling discretizes the dimensions,
and the terrain retains its physical material and compaction.
`AndFlatInCenterCfg` defaults to a sharp boundary (`transition_width=0.0`)
and randomized orientation. Set `randomize_orientation=False` for a fixed plane.
Omit the step or set `enabled=False` to leave the recipe output unchanged.
See the [H1 task's spawn settings](../tasks/unitree_h1_locomotion_deformable_terrain.md#spawn-and-terrain-settings)
for an example of overriding the step from the command line.

### Initial soil state and particle sizing

Deformable terrain exposes the following optional physical settings:

| Field | Default | Behavior |
| --- | --- | --- |
| `initial_compaction` | `1.0` | Density ratio relative to the material's nominal state; values below one initialize looser soil. |
| `initial_compaction_depth` | `None` | Apply compaction through the whole soil depth, or specify a positive surface-layer depth in metres. |
| `soil_particle_size_scaling` | `1.0` | Scale AGX's target particle radius independently of terrain grid spacing. |

The defaults preserve nominal compaction and unscaled particles. See the
[deformable H1 task guide](../tasks/unitree_h1_locomotion_deformable_terrain.md#playback-settings-and-overrides)
for an example of task-specific training and playback settings.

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

### Avalanche evaluation on reset

`DeformableTerrain.reset()` always calls AGX's `triggerForceAvalancheAll()` after
restoring heights and initial compaction. It queues the full native evaluation;
AGX processes it during simulation stepping. Runtime avalanching is unchanged.
There is no guarded mode or setting to skip the forced reset evaluation.
See the [reset reference](../reference/reset.md#terrain).

### Terrain readiness during reset

`TerrainBaseCfg.relaxation` is a `TerrainRelaxationCfg`, disabled by default.
Enabled terrain joins assets in the existing scene-owned relaxation lifecycle.
The scene steps AGX before collecting statuses, requires consecutive stable
steps, and applies its shared maximum-step and failure policy. Rigid terrain
reports ready; deformable terrain queries two native booleans:

- `isAvalanching()`: soil actually moved through avalanching during the last step.
- `hasQueuedAvalancheVertices()`: candidates remain queued for evaluation.

A deformable terrain reports ready only when both are false. A quiet previous
step is not sufficient when work is still queued. The check does not inspect
height arrays, cached repose thresholds, timestamps or free-particle velocities.
It establishes avalanche readiness, not that every particle or asset has settled.

**AGX requirement:** opt-in deformable-terrain readiness uses the Python APIs
included in AGX 2.50.0.0. Existing tasks leave terrain participation disabled
by default. [AGX MR 4873](https://git.algoryx.se/algoryx/agx/-/merge_requests/4873)

```python
from agxcave.agxenvs.terrains.terrain_model_cfg import TerrainRelaxationCfg

terrain_cfg.relaxation = TerrainRelaxationCfg(enabled=True, required=True)
```

Disabled native avalanching or blocked vertices can leave candidates queued.
Required terrain then stays unready and reaches the scene's shared step budget;
AGXCave does not clear the queue or silently declare it settled. Choose disabled
or optional terrain participation explicitly if waiting for those candidates is
not intended. `required=False` reports status without gating scene success;
disabling scene relaxation skips all participants and performs no physics steps.

Check that the scene's reset budget is sufficient for the terrain and assets
to settle in your task. See the [reset lifecycle](../reference/reset.md#scene-owned-reset-relaxation)
for details on the shared step budget and failure policy.

### Measuring reset work

With AGX 2.50 sourced, run the terrain-only benchmark:

```bash
NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  uv run python scripts/debug/benchmark_terrain_reset.py \
  --suite --output /tmp/terrain-reset-review.json
```

Fresh-process cases cover 751x751/.08m/particle1 and 801x801/.02m/particle.5 at
difficulties 0 and 5. They measure the first reset, a repeated regenerated reset,
and a reset after deliberately hardening a native column. Times include the
forced evaluation and shared relaxation; height hashing, mass and particle
counts are collected outside the timed region. This is not a training benchmark
or a comparison with the removed guarded optimization.

### Height scanner live reads

`HeightScannerCfg.height_read_mode` defaults to `"snapshot"`, preserving copied
terrain values and the configured refresh/sampling policy. The H1 deformable
locomotion task selects `"live"` for its small scanner; rigid H1 keeps its
reset-only snapshot. In live mode, interpolation uses a fresh view of native
vertex storage and reads the needed corners without copying the complete
terrain grid.

Other tasks can opt in on their own scanner configuration:

```python
scanner_cfg.height_read_mode = "live"
scanner_cfg.update_terrain_heights_every = "step"
scanner_cfg.update_period = 0.0
```

Live mode requires `update_terrain_heights_every="step"` and `update_period=0`.
The sampled `data` buffer still refreshes when due; explicit point/grid queries
read current native heights, including changes within a tick. Views are
reacquired before queries and after resets, rather than reused across native
updates. Both modes use the same interpolation and relative-height rules. Set
`bounds_error=False` and `fill_value=None` to extrapolate outside the grid.
Queries must run synchronously on the simulation
thread: physics steps, terrain resets and native mesh changes must not run
concurrently with interpolation. Sampled results are separate arrays; editing
the terrain later does not change an already buffered reading. Use snapshot mode
for reset-only terrain caches or nonzero sampling periods. Avoiding complete
grid copies is most useful when scanning a few points on a large heightfield;
this is not a general speedup guarantee for every scan size.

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

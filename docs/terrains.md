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

The defaults preserve nominal compaction and unscaled particles. The guarded
reset policy supports loose or nominal initial compaction, subject to the native
material conditions below; it does not require a task-specific preset.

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

`reset_avalanche_mode="full"` retains the original native whole-terrain scan.
`"guarded"` is an explicit optimization for stable homogeneous soil. It does
not disable runtime avalanching and no existing task enables it by default.

The supported conditions are physical properties, not material names:

- Initial compaction at most `1.0`; any valid initial-compaction layer depth.
- A single terrain material with swell factor `1.0`, a finite non-negative
  angle-of-repose compaction rate, and an effective repose angle between zero
  and pi/2. The native properties are inspected after height/compaction reset.
- Enabled native avalanching with a finite non-negative avalanche error
  threshold, no authored slope overrides, and all eight-neighbor
  surface slopes below 95% of the base material repose tangent.

Other conditions, including compacted initial soil, swelling materials, mixed
materials and unstable slopes, retain the full native scan. Material names and
H1's sand/compaction/depth preset are not embedded in the policy.

AGX computes the base tangent from friction plus delta repose and scales it by
compaction, with a multiplier of at least one. In the supported loose/nominal
reset state that multiplier is one. Height/compaction reset can leave previously
hardened cached thresholds behind: guarding inspects every eligible column and
queues stale thresholds through AGX's own avalanche API. It never writes the cache
itself. Locked borders retain native full-scan treatment. The first reset can
queue every column and be slower; the benefit targets repeated resets. These
native assumptions must be revalidated when upgrading AGX.

`terrain.last_reset_avalanche` records mode, fallback reason and queued columns
(`None` for full scans). **It reports queued work, not physical convergence.**

### Terrain readiness during reset

`TerrainBaseCfg.relaxation` is a `TerrainRelaxationCfg`, disabled by default.
Enabled terrain joins assets in the existing scene-owned relaxation lifecycle;
the scene steps AGX, collects each participant's status, applies consecutive
stable-step requirements, and enforces the shared maximum-step/failure policy.
Native queue operations remain in `DeformableTerrain`. A zero-column queue
result does not bypass the first physical step or these readiness checks.

The terrain's status requires an actual simulation step after preparation,
surface-height changes within the configured tolerance, no native modified
surface vertices, and free-soil particles below configured linear/angular speed
limits. Defaults are `max_height_change=1e-6` metres,
`max_particle_speed=0.05` m/s and `max_particle_angular_speed=0.05` rad/s.
These are convergence criteria, not a claim that a fixed number of steps settles
all scenes. An unstable cliff can need a larger scene-level budget; hitting it
with required terrain raises normally unless `fail_on_unstable=False`.

Selecting `"guarded"` requires enabled terrain participation. Full-scan terrain
can also opt in independently. For example:

```python
from agxcave.agxenvs.terrains.terrain_model_cfg import TerrainRelaxationCfg

terrain_cfg.reset_avalanche_mode = "guarded"
terrain_cfg.relaxation = TerrainRelaxationCfg(enabled=True, required=True)
```

The material and soil parameters remain task configuration. Setting
`required=False` reports terrain status without gating scene success; explicitly
disabling scene relaxation skips all participants and performs no steps. Those
settings deliberately weaken the readiness guarantee. The default full policy
and disabled terrain participation preserve existing task behavior.

### Benchmarking reset work

After sourcing AGX, run the terrain-only paired benchmark:

```bash
NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  uv run python scripts/debug/benchmark_terrain_reset.py \
  --suite --output /tmp/terrain-reset-review.json
```

Fresh-process full/guarded pairs cover 751x751/.08m/particle1 and
801x801/.02m/particle.5 at difficulties 0 and 5. Each records the first reset,
a repeated regenerated reset, and reset after deliberately hardening a native
column. Measurements include the queue decision and shared relaxation;
height/repose-cache hashes, solid mass and particle counts are compared outside
the timed region. Construction and diagnostic costs are recorded separately.
This measures terrain reset work, not robot interaction or training throughput.
See the [review and measured results](terrain_reset_review.md) for the current native evidence and limitations.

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

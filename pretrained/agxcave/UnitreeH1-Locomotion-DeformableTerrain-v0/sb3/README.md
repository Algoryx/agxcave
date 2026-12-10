# H1 deformable-terrain locomotion checkpoints

Both Stable-Baselines3 PPO policies continued from the bundled flat-ground H1
checkpoint for 8,064,000 additional environment steps. They used matched PPO
settings and the same roughness curriculum rules. Both end at 208,069,632 total
steps and use 75 observations and 19 actions. Observation normalization is disabled.

| Checkpoint | Training surface | Source run |
| --- | --- | --- |
| `sand_trained.zip` | Rough deformable sand with foot deformers | `h1_adapt_20261109_c`, continuing runs A and B |
| `solid_trained.zip` | Rough rigid heightfield with standard H1 feet | `h1_rigid_rough_control_20261123_c`, continuing the matched rigid runs A and B |

## Training provenance

- AGX Cave revision `a40c257603e96a7121c4a8cf02f596c3537d2c76`.
- AGX `2.42.3.1-67c3295a4a`, with the external-deformer edge fix backported.
- `artificial-terrains` 0.18.
- The final sand-trained stage added 4,608,000 steps with 48 workers and seed 321.
  It used a 751 × 751 grid at 0.08 m spacing, particle scale 1.0, 1 m soil depth,
  and compaction 0.85 in the top 0.10 m. Its curriculum levels ranged from 1.5 to 3.5.

The ZIP files contain the original training checkpoints.

### Checkpoint hashes

| Checkpoint | SHA-256 |
| --- | --- |
| `sand_trained.zip` | `ca9f717914183bf8c6ec6a44cba3baccbff974a9c2ee11670325b3378c7d33ad` |
| `solid_trained.zip` | `c36da35f8d125c7cce6eec729c9ae83c405efeac84e722f8414b066771f51e44` |

## Shared playback configuration

Both ZIPs use the `env.yaml` and `agent.yaml` in this directory when played on
the deformable task. The [task guide](../../../../docs/tasks/unitree_h1_locomotion_deformable_terrain.md)
shows how to play either checkpoint on the same rough sand with native OpenPLX
foot deformers.

`agent.yaml` records the sand-trained run settings. The solid-trained agent
settings differ in the experiment name. `env.yaml` is a playback-compatible
copy of the sand-trained run configuration. It selects the OpenPLX robot and
its sensor attachments, uses portable asset paths, and reflects the current
AGX Cave material, rendering and sensor configuration. In the foot contact
material, `surface_viscosity: 1.0e-5` became `friction_compliance: 1.0e-5`, and
`damping: 0.075` became `attenuation: 37.5` for the 0.002 s physics timestep.

For older experimental runs, work on a copy of the saved `env.yaml`. Use the
bundled configuration as a reference for obsolete fields such as
`scene.foot_ground_cm.mode`, `scene.terrain.reset_avalanche_mode` and
`scene.target_position`. The H1 loader migrates the former Python foot-deformer
asset and its attachment names. Other legacy fields, including material
parameters, need to match the current schema.

## Reproducing the original experiments

The original evaluation used an unflattened spawn area. The registered task
now supplies a flat center even when a saved config lacks the field. Set
`env.scene.terrain.heightfield.flat_patch.enabled=false` for an unflattened
heightfield. The sand-trained run used guarded avalanche resets. Current playback
queues the full native scan on reset.

The task profile sets the evaluation terrain and gait, while the initial gait
phase is sampled at reset. For exact replay, record the AGX and dependency
versions, terrain seed, applied commands and initial gait phase. The current
`artificial-terrains` minimum, 0.20.1, includes the fix for global NumPy RNG
consumption during preset discovery in 0.20.

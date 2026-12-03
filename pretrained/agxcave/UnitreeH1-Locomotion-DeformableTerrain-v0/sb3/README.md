# H1 deformable-terrain locomotion reference policies

Both policies can be played on the deformable-terrain task with the same
foot deformers and terrain. Both continued from the standard flat-ground H1
checkpoint for 8,064,000 environment steps using matched PPO and roughness
curriculum settings.

| Checkpoint | Training surface | Source run |
| --- | --- | --- |
| `sand_trained.zip` | Rough deformable sand with foot deformers | `h1_adapt_20261109_c`, continuing runs A and B |
| `solid_trained.zip` | Rough rigid heightfield with standard H1 feet | `h1_rigid_rough_control_20261123_c`, continuing the matched rigid A and B runs |

Both checkpoints end at 208,069,632 total environment steps. The original
flat-ground policy is available in the standard locomotion task directory.

## Sand-trained checkpoint and shared playback configuration

- Task: `agxcave/UnitreeH1-Locomotion-DeformableTerrain-v0`.
- Framework: Stable-Baselines3 PPO; 75 observations and 19 actions.
- Source training revision: `a40c257603e96a7121c4a8cf02f596c3537d2c76`.
- Training used artificial-terrains0.18 and patched AGX 2.42.3.1-67c3295a4a.
- Source run: `h1_adapt_20261109_c`, continuing runs A and B.
- Final timestep counter: 208,069,632, including the pretrained model's history.
- C stage: 4,608,000 additional samples, 48 workers, seed321.
- Training domain: sand_1, 751² cells at .08m, particle scale1, depth1m,
  initial compaction .85 in the top .10m, roughness curriculum1.5–3.5.
- Model SHA-256: `ca9f717914183bf8c6ec6a44cba3baccbff974a9c2ee11670325b3378c7d33ad`.

Both ZIPs are byte-for-byte copies of their final training checkpoints.
`agent.yaml` retains the sand-trained run settings. The corresponding
solid-trained agent settings differ only in the experiment name. Observation
normalization is disabled for both checkpoints.

The shared `env.yaml` is a compatibility copy of the sand-trained run snapshot:
the obsolete `scene.foot_ground_cm.mode: create` field, experimental
`scene.terrain.reset_avalanche_mode` field, and unused `scene.target_position: null`
placeholder were removed to match the current APIs. C's training used guarded
avalanche resets; current playback uses the full
native scan. The original experiment records are preserved outside this
distribution. These snapshots retain C's training settings except for these
compatibility changes, while the registered task provides the current default
adaptation recipe.

## Solid-trained checkpoint

The solid-trained policy used the same AGXCave revision, AGX build, and
additional training budget as the sand-trained policy. Its rigid-heightfield
training configuration is preserved with the original experiment records.
Running it through this task loads the shared deformable-sand playback
configuration, including foot deformers.

- Model SHA-256: `c36da35f8d125c7cce6eec729c9ae83c405efeac84e722f8414b066771f51e44`.

## Playback

Use the [task guide](../../../../docs/tasks/unitree_h1_locomotion_deformable_terrain.md)
for training continuation and keyboard playback on the fine paper terrain.
Playback calls this task's `play_mode()` to select the fine paper terrain,
final gait, full commands and fixed difficulty 5. Explicit overrides are only
needed to change that profile; automatic curriculum-state restoration is separate work.
The policy is a reference checkpoint, not a guarantee of stability for every
soil, resolution, speed or terrain realization.

Exact replay also requires the dependency versions and initial gait phase.
Artificial-terrains0.20 advances NumPy's global random stream during its first
module registration, so the same numeric environment seed can produce a
different gait phase than the paper environment or an already initialized
process. A controlled 120-step comparison with the recorded phase matched the
frozen paper heights, observations, body trajectory, velocities and rewards
exactly on the current task. This is a bounded integration check; the task
continues to randomize gait phase normally. The upstream initialization behavior
is documented as a separate follow-up rather than changed in this task MR.

The current registered task adds a configurable 0.8 m flat spawn center with a
0.25 m transition on each side. This is not part of C's original training or
paper-evaluation protocol. The compatibility YAML snapshot lacks that field;
playback retains the new task's registered default. Use the task
guide's `flat_patch.enabled=false` override for unflattened historical terrain.

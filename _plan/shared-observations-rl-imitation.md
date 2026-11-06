# Shared observations for RL and imitation learning

## Goal

Define observations once and retain the Isaac Lab-style SB3 path: SB3 consumes the `policy` observation group. Support `MlpPolicy` with a concatenated vector and `MultiInputPolicy` with a flat dictionary. LeRobot collection retains its existing observation group and feature conventions. Backward compatibility for the SB3 path is not required.

## Decisions

- SB3 receives only the `policy` group; other groups, such as privileged or recording-only observations, do not automatically reach the policy.
- A concatenated `policy` group yields a Box for `MlpPolicy`; a non-concatenated `policy` group yields a Dict of named terms for `MultiInputPolicy`. Reject incompatible policy and space combinations with a clear error. Apply this to PPO and SAC.
- Leave LeRobot collection behavior unchanged: it derives features from the environment observation groups using its existing concatenated-group and non-concatenated image-group conventions. Do not introduce new collection selection, feature mappings, schema changes, or a mandatory collection group.
- The existing LeRobot collector does not support arbitrary mixed vector and image terms within one non-concatenated group. Reject unsupported selected groups before recording starts, naming the group and unsupported terms in an actionable error. Supporting those layouts is outside this plan; a shared task configuration must use the existing collection conventions if it needs collection to work today.
- Observation spaces must describe the actual unbatched shape, dtype, bounds, and modality. Image conversion must be explicit and consistent across training, playback, evaluation, and collection.
- Save resolved environment and agent configuration with training artifacts. For policy-controlled collection, reconstruct the policy observations from the saved training configuration, while the collection environment provides the dataset observations; validate both observation and action spaces.

The SB3 `policy` group is concatenated for `MlpPolicy` and non-concatenated for `MultiInputPolicy`. Other observation groups remain available to LeRobot collection according to its current behavior. A task requiring both SB3 dictionary inputs and LeRobot collection must account for the collector's existing limitations; this plan does not add a new representation or change its schema.

## Implementation Steps

1. Audit observation definitions, task registrations, SB3 and LeRobot entry points and tests, including supported legacy scripts and other framework consumers. Review `decision-log.md` before finalizing architectural decisions.
2. Extend observation term/group metadata and manager space construction to describe actual shapes, dtype, bounds and modality. Establish an explicit batch convention and deterministic term order; ensure runtime observations match spaces. Keep computation in the manager and conversions in adapters.
3. Audit the existing LeRobot feature generation and observation conversion as compatibility constraints. Keep their public behavior and schemas unchanged; do not introduce new selection or mapping configuration.
4. Refactor `EpisodeStatsWrapper` and the SB3 observation adapter to extract only `policy`. Handle concatenated Box and flat Dict spaces; convert tensor leaves to NumPy, remove only actual batch dimensions, and keep statistics separate from observation conversion. Validate `MlpPolicy` and `MultiInputPolicy` against the resulting space.
5. Use the same adapter and resolved configuration for PPO/SAC training, playback, video evaluation, checkpoint resume, and supported scripts. Video evaluation must use the resolved training configuration rather than task defaults. Validate loaded model observation spaces.
6. Support per-key VecNormalize for dictionary observations, normalizing vectors by default and excluding images; preserve settings and statistics for checkpoints, evaluation, playback and collection. Handle concatenated MLP vectors as a single space.
7. Define the image contract for existing channel-first float RGB in [0, 1] and configure SB3's already-normalized image handling to avoid double scaling. Ensure image metadata causes CNN extraction and document unsupported image modalities and custom extractors. Evaluate rollout/replay memory at realistic image resolutions.
8. Preserve existing LeRobot feature generation, frame conversion, schema, group naming and observation-before-action alignment. Add early validation during feature generation for non-concatenated groups containing unsupported non-image terms; fail before dataset creation or recording with the group and terms identified. Run existing collection tests to detect regressions from shared observation manager changes.
9. Update policy-controlled collection to reuse the SB3 adapter and saved normalization and training configuration. Validate spaces and support PPO and SAC checkpoints. Preserve the current collection configuration and sample from the same simulation state.
10. Migrate task configurations and document a concatenated state-only MLP example and a dictionary policy example with camera observations. Explain the policy boundary, existing LeRobot collection limitations, normalization, and intentional SB3 artifact incompatibility. Add a change entry under `changes/`.

## Verification

- Test that SB3 uses only `policy`, existing LeRobot collection behavior is unchanged, and shapes, bounds and dtypes match observations.
- Test PPO and SAC with `MlpPolicy` and a concatenated vector, and with `MultiInputPolicy` and mixed vector/image inputs; confirm CNN extraction and clear errors for incompatible spaces.
- Test subprocess and dummy vector environments, terminal observations, per-key normalization, checkpoint resume, playback and video evaluation with configuration overrides.
- Run existing collection, schema, playback and robot consumer tests. Verify unsupported non-concatenated vector or mixed vector/image groups fail before dataset creation or recording with an actionable error, while supported image groups continue to work.
- Run SB3 training and policy-controlled collection smoke tests using configurations supported by the existing collector, including PPO and SAC checkpoint loading. Report camera or rendering limitations and any unsupported mixed observation layouts.
- Run `uv run ruff check`, `uv run ruff format`, and relevant pytest tests, expanding to `uv run pytest` as appropriate. If AGX is not sourced, tell the user to source the local AGX Dynamics environment.

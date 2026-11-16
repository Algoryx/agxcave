# Configured scene frames (issue 133)

## Goal
Replace the special scene target singleton with named FrameCfg / Frame entities,
keeping command goals owned by command terms. User owns commits and publication.

## Implementation Steps
- [x] Verify clean feature/configured-scene-frames_113 checkout, upstream and base;
  read handoff, repository instructions and decision log; revalidate source audit.
- [x] Explain ownership, pose, typed access, lifecycle and explicit YAML migration.
- [x] Add FrameCfg / Frame and phased scene registration; remove singleton API.
- [x] Update reset events and stone consumers; migrate rock-capturing variants.
- [x] Reuse Frame for private command markers and add explicit command cleanup.
- [x] Update existing coverage and add native pose/lifecycle, command ownership,
  consumer consistency and migrated saved-config loading tests.
- [x] Document migration and add branch release fragment; run focused checks and
  compare Pyright with unchanged main using the same environment.

## Verification
Dedicated worktree .venv (`uv sync --extra learn`), verify interpreter/package path.
Use process-scoped installed AGX setup for native checks. Run scoped Ruff,
focused pytest and relevant broader coverage. No training or visible viewer runs.
Use native observer frames and OSG nodes for ownership checks. Test multiple
frames, nonidentity orientation, reset-before-event order, missing names,
visualization-independent updates, idempotent cleanup, command isolation,
reward/termination live-target agreement, and migrated YAML through loaders.

## Decisions
- Frame configuration uses world-space `pos`, quaternion `rot` (x,y,z,w), optional
  visualization; no parent graph or asset inheritance.
- Frames use CREATE and cfg.class_type(cfg); scene.frames is a read-only typed
  mapping. SceneEntityCfg accepts frame references.
- Reset restores configured poses before sensors; reset events then update an
  existing named frame, preserving orientation. No duplicate env goal attribute.
- Frame owns native observer and visual teardown. Commands own private markers;
  command manager closes them before scene/simulation teardown.
- Stone consumers share live frame `target`; preserve reward 3-D distance and
  termination YZ distance, gates and thresholds.
- Saved YAML migration is explicit/documented: remove null target_position;
  replace non-null target_position with the task's declared FrameCfg mapping.
  No generic configuration compatibility hooks or per-loader automatic rewrite.
- Source audit: only rock capturing declares target_position (Easy/Vision inherit);
  event has no configured task callers or env-attribute consumers; command marker
  has no cleanup and ignores visibility flag; SB3 loader and Hydra both update via
  ConfigBase.from_dict, whose recursive updater bypasses nested overrides.
- Baseline: clean HEAD and origin/main 8a6a98ed5c91b012bf1c5623d6cd4a8d7e5afc9e.
  No bundled pretrained YAML files found. AGX_DIR absent in parent PowerShell.

## Validation progress
- Dedicated Python 3.12.10 environment installed with learning extras; executable
  and agxcave.__file__ point to this worktree. AGX 2.42.3.0 imported successfully.
- Native frame/command and YAML/Hydra tests: 23 passed after correcting a test
  that dereferenced a borrowed native pointer after close and updating manual
  scene fixtures with the new registry.
- Repository Ruff check and format check passed (473 files formatted).
- Main baseline exported to ignored .venv/main-baseline; same interpreter and
  AGX setup: 2 Pyright errors, 0 warnings. New test annotation errors corrected;
  final comparison: 1 error, 0 warnings (pre-existing reach_difficulty assignment
  in excavator/mdp/curriculums.py:179). Added a material-existence assertion to
  the scene material test to resolve one pre-existing optional-access diagnostic.
- Broader focused pytest: 222 passed in 282.82s, one existing Gymnasium task
  version deprecation warning. Includes every registered task: create, reset,
  five simulation steps and close.
- Final refinements (native mesh consumer, YAML quaternion restoration, reset
  ordering and material existence): 16 passed, 73 deselected.
- Strengthened orientation-reset check (overwrite live rotation before reset):
  1 passed, 9 deselected. Final repository Ruff and diff checks passed.
- Checks requiring Python subprocess discovery/temp-directory access run outside
  the restricted sandbox; sandbox-only Pyright results are not valid baselines.

## Final verification scope
The 222-test run covered test_interactive_scene, test_scene_registries,
test_uniform_position_command, test_scene_frames, test_scene_frame_loading,
test_manager_based_env, test_play_cli, test_hydra_utils, test_events,
test_command_overrides and test_init_and_close_env. Five pytest workers as
configured by pyproject.toml; Python 3.12.10, AGX 2.42.3.0. Used ignored .venv
paths for pytest temporary files and Pyright baseline artifacts. No training or
visible interactive simulation performed. Full unrelated pytest suite not run.

## Suggested MR title and description
Replace singleton scene targets with configured frames (issue 133)

Scene targets could disagree after runtime updates because stone rewards read
initial config while termination read a runtime singleton. Introduce named
FrameCfg / Frame entities with world pose, optional axes, typed registry access
and explicit reset/close lifecycle. Both stone consumers now read the same live
frame; command tensors retain ownership of command goals and private visuals.

Migrate rock-capturing configs and reset sampling. This removes target_position,
target_frame and implicit frame creation; existing saved/external YAML requires
the documented explicit migration in docs/scene_frames.md. Native lifecycle,
command isolation and migrated SB3/Hydra loading are covered by tests.

Validation: focused native regression suite and final changed-test checks pass;
Ruff passes; Pyright improves from two errors on unchanged main to one existing
error. No commits, pushes or MR publication performed.

## Test cleanup requested after review
- [x] Avoid simulation setup for the five invalid-config cases; verify that the
  Frame constructor rejects invalid settings before accessing the simulation.
- [x] Keep ordinary repeated target updates in the existing registry test; keep
  one reset-then-sample check in the native frame lifecycle test.
- [x] Leave manual-command persistence across reset to the existing command
  tests; focus the new command test on marker isolation, visibility and cleanup.
- [x] Retain all seven new test functions / thirteen cases; run affected tests,
  Ruff and Pyright after cleanup. No production changes needed.

Cleanup verification: 55 passed in 24.00s across test_scene_frames,
test_scene_frame_loading, test_scene_registries, test_uniform_position_command
and test_command_overrides. All 7 new functions / 13 cases retained. Repository
Ruff check, format check (473 files), and git diff --check passed. Project-wide
Pyright remains at 1 existing error / 0 warnings. Only test_scene_frames.py and
this plan changed during cleanup; production behavior is unchanged.

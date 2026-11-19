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
- [x] Reuse Frame for private command markers and hide visuals during teardown.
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
visualization-independent updates, simulation-owned cleanup, command isolation,
reward/termination live-target agreement, and migrated YAML through loaders.

## Decisions
- Frame configuration uses world-space `pos`, quaternion `rot` (x,y,z,w), optional
  visualization; no parent graph or asset inheritance.
- Frames use CREATE and cfg.class_type(cfg); scene.frames is a read-only typed
  mapping. SceneEntityCfg accepts frame references.
- Reset restores configured poses before sensors; reset events then update an
  existing named frame, preserving orientation. No duplicate env goal attribute.
- Native observer lifetime matches the simulation; SimulationContext.close()
  removes observers with CLEANUP_ALL. Scene/command teardown hides visuals through
  set_debug_vis(False), without an independent Frame.close() or closed state.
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
and documented reset and simulation-owned observer lifetime. Both stone consumers read the same live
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

## MR !322 review comment 1 (17 November 2026)
Viktor identified that environment teardown already removes observer frames.
No supported workflow requires disposing a frame independently of its simulation.
- [x] Remove Frame.close(), optional native-frame state and closed-state guards.
- [x] Remove command-specific close plumbing; use existing visibility APIs to
  detach axes during scene/environment teardown. Simulation cleanup owns native
  observer removal, including command markers.
- [x] Adapt existing tests to simulation lifetime and normal context teardown;
  preserve all seven new test functions / thirteen cases.
- [x] Update lifecycle documentation. Historical validation above describes the
  original implementation; this section records the revised teardown contract.
- [x] Run focused native checks, Ruff and Pyright; record results before handoff.

Review comment 1 verification: 113 passed in the focused scene, command,
environment and SimulationContext suite. Two headless task smoke tests passed
(Rock-Capturing-Easy-v0 and Excavator-Reach-3d-v0), including reset, five steps and
normal environment close. The only pytest warning was the existing deprecated
Rock-Capturing-Easy-v0 version. Repository Ruff check and format check passed
(474 files); git diff --check passed. Project-wide Pyright: 0 errors, 0 warnings;
updated pyright-status.txt. All seven new test functions / thirteen cases remain.
No commits, pushes or review replies posted; the user handles publication.

## MR !322 review comment 3 (17 November 2026)
- [x] Confirm root() returns an OSG Group and SimulationContext creates a scene
  root even in headless mode with render_interval=0.
- [x] Remove the unnecessary root-is-not-None guards in Frame.set_debug_vis().
- [x] Use the real headless scene root in the existing visual-toggle test;
  replace the artificial absent-root cases with initial debug_vis off/on cases.
  Keep all seven test functions / thirteen cases.
- [x] Run focused tests, Ruff and Pyright and record results.

Review comment 3 verification: 38 passed in test_scene_frames,
test_simulation_context and test_uniform_position_command. The frame visual test
uses the real scene root while rendering is disabled. Repository Ruff check,
format check (474 files), and git diff --check passed. Project-wide Pyright:
0 errors, 0 warnings. No commits, pushes or replies posted.


## MR !322 review comment 4 (17 November 2026)
- [x] Add Frame.get_pose() / set_pose() using the existing AgxPose type:
  (agx.Quat rotation, agx.Vec3 position), both in world coordinates.
- [x] Use set_pose() to restore the configured pose in reset().
- [x] Add one native test for nontrivial pose round-trip, native transform,
  position-only movement retaining orientation, and reset; document the API.
  This adds one focused case: eight new functions / fourteen cases in total.
- [x] Run focused tests, Ruff and Pyright and record results.

Review comment 4 verification: 82 passed across test_scene_frames,
test_interactive_scene, test_scene_registries, test_uniform_position_command and
test_agx_math. Repository Ruff check, format check (474 files) and git diff --check
passed. Project-wide Pyright: 0 errors, 0 warnings. No commits, pushes or replies
posted; the user handles publication.

## MR !322 review comment 5 (17 November 2026)
- [x] Confirm the installed SDK's agxOSG/utils.h declares the ObserverFrame
  createVisual overload as returning osg::MatrixTransform*, with scale=1.
- [x] Add that precise overload to typings/agxOSG.pyi; retain the existing
  fallback for other createVisual overloads without expanding their scope.
- [x] Remove the now-unnecessary cast and explanatory SWIG comment from Frame.
- [x] Verify native visualization tests, inferred return types for calls with
  and without scale, repository Ruff and project-wide Pyright.

Review comment 5 verification: 15 native frame/position-command tests passed.
Project-wide Pyright and a separate temporary assert_type probe for createVisual
with default and explicit scale both reported 0 errors / 0 warnings. The probe
confirms osg.MatrixTransform is inferred, rather than falling back to Any.
Repository Ruff check, format check (474 files) and git diff --check passed.
No new permanent tests, commits, pushes or replies posted.

## MR !322 review comment 6 (17 November 2026)
- [x] Remove the explicit pos/rot tuple-length and finite-component checks
  highlighted in FrameCfg.validate(). Typed tuples and native constructors
  handle the pose argument shape; no extra adapters or validation added.
- [x] Retain the separate unit-quaternion and finite positive visual-scale
  constraints, which were outside the highlighted lines.
- [x] Update the existing five-case validation matrix to those constraints:
  zero, non-unit and non-finite quaternion; zero and non-finite visual scale.
  No test functions removed; eight new functions / fourteen cases remain.
- [x] Run focused tests, Ruff and Pyright and record results.

Review comment 6 verification: 41 passed across test_scene_frames,
test_scene_frame_loading and test_interactive_scene. Repository Ruff check,
format check (474 files) and git diff --check passed. Project-wide Pyright:
0 errors, 0 warnings. No commits, pushes or replies posted.

## MR !322 follow-up: concrete createVisual overloads (18 November 2026)
- [x] Recheck installed agxOSG/utils.h and GeometryNode.h and inventory all
  repository createVisual callers.
- [x] Replace the unrestricted createVisual fallback with concrete ObserverFrame,
  Geometry, RigidBody and Assembly overloads, preserving native defaults and
  positional arguments. Add GeometryNode's MatrixTransform inheritance.
- [x] Run project-wide Pyright, explicit positive/negative type probes, native
  return-type probes for all four overloads, and relevant visualization tests.
- [x] Run Ruff and diff checks and record results; leave commits/publication to
  the user.

- [x] Complete GeometryNode's native default/geometry constructor declarations.
  Stricter typing exposed two nullable observer lookups in debug scripts; use
  the excavator's already-checked cabin_frame. Replace object() visual-node
  stand-ins with real GeometryNode instances in viewer/environment tests.

Verification: 93 passed in frame, viewer, rigid-body visibility/assets, scanner
and terrain tests. After adapting viewer fixtures, 47 viewer/environment tests
passed (these runs overlap). A native headless probe verified all four overload
return types with default and explicit options, plus GeometryNode constructors.
Project-wide Pyright: 0 errors, 0 warnings. A temporary assert_type probe verified
eight createVisual forms and two GeometryNode constructor forms; a separate
negative probe confirmed all six invalid source/root/option/arity calls are
rejected. Both temporary source probes were removed. No unrestricted createVisual
fallback remains. No permanent tests removed or added, no ignores introduced.

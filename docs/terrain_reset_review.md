# Native terrain reset readiness

## Scope

Terrain participates in the existing scene-owned relaxation lifecycle only when
explicitly enabled. Deformable reset always triggers the full native avalanche
evaluation. The guarded optimization, queue diagnostics, height snapshots,
per-column cache checks, timestamp tracking and free-particle checks have been
removed. This revision makes no claim to preserve the old guard's speedup.

## Native dependency and readiness

The implementation requires `Terrain.isAvalanching()` and
`Terrain.hasQueuedAvalancheVertices()` from AGX MR 4873, reviewed at
`421714b3c4140603a683451b7897bf450209afb4`. Both methods are exposed in Python by
that commit. The installed patched AGX-2.42.3.1-67c3295a4a binary lacks them.
Keep the merge blocked until a compatible AGX build passes native validation.

The scene steps before collecting status. Readiness requires no actual last-step
avalanche movement and no queued candidates. These are different native signals:
queueing a forced evaluation alone does not mean soil moved. Queued work can
remain when native avalanching is disabled or candidates are blocked. Required
terrain stays unready in that case and uses the existing shared failure budget;
optional or disabled participation provides an explicit escape from that policy.

The check does not promise free-particle settlement or whole-scene convergence.
The shared lifecycle continues to handle robot/asset status, consecutive stable
steps, maximum steps and cleanup. Terrain preparation/finalization need no
additional state, and rigid terrain is always ready.

## Why modified vertices were removed

A forced scan on flat terrain can report modified vertices even when heights
and total solid mass did not change. In the installed build, a 21x21 flat sand
probe reported 441 modified vertices on step 1, then zero on steps 2 and 3,
with zero height and mass changes throughout. Waiting for those broad update
records can delay the earliest jointly stable step and change robot settling.
The new activity flag records actual soil transfers instead.

Earlier H1 checks found that enabling terrain participation with modified-vertex
readiness could exhaust the default five-step budget or require 157 steps under
an enlarged budget. Verify the actual new-API behavior and H1 initial state;
do not treat the native API as a guarantee that every scene settles quickly.

## Validation status

- New status-contract tests exercise the two independent booleans explicitly.
- Existing installed-build regressions verify forced processing of unstable
  surfaces, restored compaction and clearing of soil particles.
- Real native readiness/lifecycle tests require the new API and are skipped
  explicitly when it is absent; contract mocks are not native validation.
- Installed-build verification: **1,915 passed, six skipped** in 122.96 s,
  including five explicit new-API skips and one existing device skip. Ruff and
  scoped type checks pass. All 27 registered task configs retain disabled terrain
  participation (18 terrain configs).
- The full new-API H1 reset-budget and initial-state checks remain a merge blocker.
- Initial-compaction checks are retained where AGX setters warn/ignore invalid
  input instead of raising. The layer-depth bound is an AGXCave constraint.

Historical experiment evidence remains outside the repository under notes/
framework/guarded_avalanche_review_20261118, avalanche_skip_scan_validation_20261118
and avalanche_api_review_20261118. Those measurements describe earlier policies,
not the performance of this revised native-status implementation.

See [terrain configuration](terrains.md#terrain-readiness-during-reset) for usage
and [the reset lifecycle](reset.md) for scene orchestration.

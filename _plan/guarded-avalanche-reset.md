# Native avalanche reset readiness — 19 November 2026

## Goal

Replace the guarded optimization with a small terrain participant using AGX's
native avalanche activity and pending-work APIs. Always queue the forced scan.
This revision supersedes the historical guard design retained below.

## Implementation steps

- [x] Review AGX MR 4873 at 421714b3c4 and its Python binding contracts.
- [x] Remove guarded queueing, diagnostics, snapshots, timestamps and particle checks.
- [x] Query isAvalanching() and hasQueuedAvalancheVertices() after each scene step.
- [x] Replace obsolete guard tests with reset/native-status/lifecycle coverage.
- [x] Update benchmark, docs and release fragment for the new dependency.
- [x] Run available checks; record native cases blocked by the installed AGX API.

## Decisions

- No opt-out from the forced reset scan and no changes to runtime avalanching.
- Readiness requires no last-step avalanche movement and no queued candidates.
  Disabled/blocked processing with pending work stays unready and uses the shared
  required/optional/step-budget policy. No special polling or fallback algorithm.
- Terrain participation remains disabled by default; rigid terrain is always ready.
- No compatibility shim for the old native API. New native integration coverage
  must run on a build containing AGX MR 4873 before this MR can merge.
- Keep initial-soil checks where native setters warn/ignore invalid input, plus
  the AGXCave layer-depth constraint. Remove duplicate relaxation validation.
- Do not modify the deformer branch, install/rebuild AGX, commit or push.

## Verification

Completed on 19 November 2026:

- Focused reset/compaction/scene tests: 64 passed, 5 skipped in 15.83 s.
- Full suite: 1,915 passed, 6 skipped, one existing Gym warning in 122.96 s.
  Five skips explicitly require the new native APIs; one existing device skip.
- Whole-repository Ruff check/format pass; scoped Pyright reports zero errors
  and warnings using the project interpreter and sourced AGX environment.
- All 27 registered task configs audited: 18 terrains, none enables terrain
  participation. Existing defaults remain unchanged on the installed old build.
- Superseded guarded-specific tests are replaced with native-status contract,
  forced-reset and future native lifecycle coverage; their previous source is
  preserved in notes/framework/avalanche_native_api_implementation_20261119.
- Raw logs and audit are preserved in that notes directory. No commit, push,
  deformer-branch edit, native rebuild or installation was performed.

### Required before merge

The installed patched AGX-2.42.3.1-67c3295a4a lacks isAvalanching() and
hasQueuedAvalancheVertices(). Contract mocks verify Python status mapping only;
they are not new-API runtime evidence. Keep the MR blocked until a compatible
native build runs the five integration cases and the H1 five-step-budget /
initial-state checks. Also exercise blocked candidates and enabled/disabled
avalanching against that build. No scan-cost or bulk-compaction optimization
is included in this revision.

---

## Historical extraction and guard review (superseded)

# Guarded avalanche reset extraction and review

## Goal

Extract the existing guarded avalanche prototype from the H1 deformable-locomotion
MR into a separate branch based on main. Keep the original full native scan as
the default and preserve the deformers branch until the user starts step 2.

## Implementation steps

1. Fetch origin/main and create `perf/guarded-avalanche-reset` in its own worktree.
2. Install the locked learning dependencies into this worktree's `.venv`.
3. Transfer the guarded queue policy, configuration, native regression tests,
   documentation, and minimal initial-compaction prerequisites.
4. Run focused native regressions, lint, formatting, and scoped type checks.
5. Later: remove the optimization from the deformers MR in a separate user step.
6. Later: address the independent review concerns below before proposing merge.

## Decisions

- Source snapshot: `feature/h1-locomotion-deformable-terrain` at `ebff09c1`.
- Main baseline: `13890cb9` (freshly fetched on 2026-11-18).
- Preserve current queue behavior during extraction; do not redesign relaxation yet.
- Main does not contain the initial-compaction fields required by this prototype.
  Carry their implementation, validation, and tests as prerequisites for now.
  Once the locomotion MR supplies these fields on main, rebase and remove the
  duplicate prerequisite diff from this MR.
- Retain main's existing terrain RNG behavior; exclude the separate seed fix,
  live height scanner, flat spawn patch, H1 task/model, and training CLI changes.
- Tests define the measured noise recipe locally instead of importing H1 config.
- Existing tasks retain full scans; only explicit configuration enables guarding.
- No commits, pushes, MR creation, training runs, or edits to the deformers branch
  are part of extraction step 1.

## Review concerns raised before implementation

- Replace or explicitly justify the hard-coded sand_1 / 0.85 / 0.10 m contract in
  the generic terrain implementation, including native repose-cache assumptions.
- Distinguish queue diagnostics from terrain readiness. `ResetAvalancheResult`
  does not establish convergence; terrain currently is not a relaxation participant.
- Keep native terrain operations in `DeformableTerrain`, and integrate terrain
  readiness into the shared relaxation lifecycle with explicit ownership.
- Benchmark the current implementation at the actual training/paper grid sizes
  on the target AGX release, including first and repeated resets and fallbacks.

## Existing evidence

Earlier 60 m / 8 cm difficulty-5 measurements reported reset plus relaxation of
2.739 s with full scans versus 1.094 s guarded. A matched 24-worker frozen-policy
workload reported 295.0 versus 419.2 samples/s. These are historical prototype
measurements, not fresh benchmarks or current training-duration predictions.
The source record is in notes/archived/performance/
h1_deformable_terrain_server_experiments_2026_11_07.md, lines 178-206.

## Verification

Extraction step 1 completed on 2026-11-18:

- Created the worktree at `/home/nikolaus/projects/agxcave-guarded-avalanche-reset`
  directly from the freshly fetched `origin/main` baseline above.
- Created its own Python 3.12.3 `.venv` with `uv sync --locked --extra learn`;
  artificial-terrains 0.20.1 and Numba 0.68.1 are installed from the existing lock.
- Native regressions: `test_terrain_reset_avalanche.py`,
  `test_terrain_initial_compaction.py`, and `test_terrain_model.py`:
  **45 passed in 12.50 s**, with the default five pytest workers.
- Whole-repository Ruff check passed; Ruff format check reported all 478 files
  formatted. Scoped Pyright for both terrain files and both transferred test
  files reported **0 errors and 0 warnings** after sourcing AGX and using the
  existing VS Code Node executable. Whitespace checks passed.
- AST comparison confirms the queue policy, slope guard, queue diagnostic type,
  and initial-compaction application exactly match the source implementation.
- The deformers worktree remains clean at its original commit. This new branch
  has no upstream, commits, or pushes yet; extracted changes remain uncommitted.

Native tests used the installed patched AGX 2.42.3.1 deformer-fix build.
No new performance benchmarks or relaxation redesign were performed in step 1.
Revalidate on the eventual official AGX release before merging.


## Review implementation — 18 November 2026

### Goal

Remove H1 preset coupling, integrate terrain convergence into scene-owned reset
relaxation, and measure actual grid sizes without changing existing defaults.

### Implementation steps

- [x] Inspect native repose calculation, queue lifetime, and public change APIs.
- [x] Replace guarded_sand with material-independent guarded mode for homogeneous
  loose/nominal soil, preserving conservative swelling/rate/slope/cache guards.
- [x] Add opt-in TerrainRelaxationCfg and explicit terrain lifecycle methods.
- [x] Feed terrain readiness into the existing shared relaxation loop; require
  enabled terrain participation when selecting guarded resets.
- [x] Test fallbacks, cache refresh, convergence/failure/disabled/optional lifecycle,
  moving particles, and unchanged task defaults.
- [x] Benchmark full versus guarded at 751x751/.08m and 801x801/.02m, including
  first/repeated resets and deliberately stale caches, with native state checks.
- [x] Update docs, release entry, type checks and full regression results.

### Decisions

The native formula uses friction plus delta repose, multiplied by a compaction
factor clamped to at least one. After our height reset, configured compaction
<=1 gives the base tangent. Guard on these properties, not sand_1/.85/.10.
Retain homogeneous material, swell factor 1, finite nonnegative hardening rate,
positive finite repose angle, no authored slopes, and conservative eight-neighbor
slope checks. Unsupported conditions still call the native full scan.

Readiness requires an actual simulation step, stable height changes, no native
modified terrain vertices, and bounded free-soil particle linear/angular speeds.
Queue diagnostics remain a separate record and never imply convergence. Terrain
hooks own native state; scene only enrolls configured participants. Existing
terrain relaxation defaults remain disabled and avalanche policy remains full.
The eventual AGX release must be revalidated; current checks use the installed
patched build. No commits/pushes or changes in the deformers worktree are authorized
as part of implementing these review fixes.


### Completed verification

- Full current suite: **1,864 passed, one skipped, one existing Gym deprecation
  warning in 143.82 s**. Full log and native benchmark JSON are preserved in the
  new notes/framework/guarded_avalanche_review_20261118 evidence directory.
- Focused native/lifecycle suite passed 52 cases before adding the extra invalid
  avalanche-error-threshold fallback; that additional case passes in the full suite.
- Whole-repository Ruff check and format check pass (479 files); scoped Pyright
  for the eight edited runtime/test/benchmark files has zero errors/warnings.
- Audited every one of the 27 registered task configs: 18 configure terrain,
  none opts into guarding or terrain relaxation. Other task defaults are unchanged.
- All four full/guarded pairs (two actual grids x two difficulties) match exactly
  for complete heights, complete cached repose tangents, solid mass and particle
  counts through first, repeated and deliberately hardened resets. Shared
  convergence takes two or three steps, with two consecutive stable statuses.
- At difficulty 5, repeated reset plus relaxation measured 4.085 -> 1.560 s on
  751/.08m/particle1 and 5.338 -> 2.676 s on 801/.02m/particle.5. First guarded
  resets remain slower; these are terrain-only single-case observations, not
  complete training throughput or robot-policy equivalence measurements.
- See docs/terrain_reset_review.md for the property-based guard justification,
  complete table, source assumptions, reproducible command and scope limits.
- The native audit also found that a negative/nonfinite avalanche error threshold
  invalidates the stable-slope argument; it now falls back instead of guarding.
- The deformers worktree remains clean and untouched. This branch's review fixes
  are uncommitted and unpushed; the earlier extraction commit is preserved.

The source comments and benchmark document describe the native assumptions
explicitly. Repeat against the official AGX release before merging; this work
uses patched AGX-2.42.3.1-67c3295a4a and does not claim release validation.

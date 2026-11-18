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

## Review work still pending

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

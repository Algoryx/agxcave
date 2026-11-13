# Remove the unused standalone evaluation framework

## Goal

Remove `agxcave.agxenvs.evaluation` and its dedicated example and tests,
reducing maintenance of an unused API. Preserve existing CLI evaluation and
playback, SB3 evaluation callbacks, and video capture.

Status: implementation and verification complete. The user confirmed that no
external projects use this API and authorized execution of this plan, including
deletion of the dedicated tests.

## Implementation Steps

1. Checked imports, exported symbol usage, documentation, and configuration
   references before deletion. Inspection found only two consumers
   outside the package: `scripts/evaluation/benchmark_example.py` and
   `tests/test_evaluation_protocols.py`. The package contained 2,254 lines
   across five Python files.
2. Obtained approval to remove the dedicated tests, as required by `AGENTS.md`.
3. Removed all five modules under `agxcave/agxenvs/evaluation/`, the benchmark
   example, and the approved dedicated test file. Preserved all tests for
   supported training, playback, and video functionality.
4. Confirmed no stale active references remain to the removed API or example.
   Preserved historical records documenting earlier fixes.
5. Added `changes/chore-remove-unused-standalone-framework.md`, documenting
   removal of the public
   `agxcave.agxenvs.evaluation` API and its standalone benchmarking, metrics,
   and report-generation utilities. The note states that existing CLI evaluation,
   SB3 evaluation callbacks, and video capture remain available. Used the
   required two-space bullet indentation; left `releaselog.md` unchanged.
6. Completed verification and recorded the results below.

## Verification

- Removed seven files (2,824 lines): five package modules, one example, and
  the dedicated tests. Added the release note. No other active references
  needed edits; CLI, SB3, video capture, and retained tests are unchanged.
- `uv run ruff check` passed. `uv run ruff format` left all 458 files unchanged.
  Scoped `git diff --check` passed.
- Pyright: nine existing errors and zero warnings, with no diagnostic changes
  compared to the pre-removal sources. `pyright-status.txt` is unchanged.
- Full suite: `uv run pytest` passed with 1,553 passed, one skipped, and
  one warning in 101.64 seconds, exit 0. The skip applies to pygame Controller
  devices; the warning is the existing Rock-Capturing-Easy-v0 deprecation.
- Coverage includes CLI startup, playback, training rendering, SB3 utilities
  and wrappers, and video capture. Reference searches found no executable
  imports or active usage instructions for the removed API.

## Decisions

- Remove the unused API outright without a deprecation shim, based on the
  user's confirmation of no external consumers and the repository consumer
  search.
- Keep existing evaluation implementations in `agxcave/cli` and
  `agxcave/agxrl/sb3` and video capture code unchanged. Initial inspection
  found no imports from the standalone evaluation package in these paths.
- Do not remove dependencies merely because the deleted package imports them;
  shared dependency cleanup requires separate evidence and is outside this scope.
- No new feature is introduced, so use existing regression coverage rather
  than adding tests that assert source files or imports have been deleted.
- Keep `decision-log.md` unchanged.

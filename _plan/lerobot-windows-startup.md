# LeRobot training startup on Windows

## Goal

Prevent the reproducible native PyArrow startup crash in the LeRobot training
wrapper, while retaining startup without sourcing AGX. Work in the dedicated
fix/lerobot-windows-startup worktree based on main at 2616ea24. Keep the artifact
paths MR and the six unrelated Windows pytest failures separate.

## Implementation Steps

1. Load the existing LeRobot dataset metadata dependency before the training
   configuration and processor dependencies. Preserve this order with a brief
   explanation and an import-sort boundary.
2. Exercise the real wrapper in fresh subprocesses for ACT, Diffusion, and GR00T,
   with AGX environment settings removed and simulation imports rejected. Use
   Hydra configuration display only, with network access disabled for Hugging
   Face dependencies; do not train or fetch data/models.
3. Add an unreleased note, run scoped Ruff checks, and verify the new regression
   fails before the workaround and passes afterward. Run existing wrapper and
   CLI regression tests with the worktree's own environment and AGX 2.42.3.0.

## Verification

- Baseline: all three new real-wrapper startup tests failed with Windows native
  exit 0xC0000005 against the unchanged wrapper (78.27 seconds). Logs are saved
  in local_only/startup-baseline-pytest.txt. Scoped Ruff lint/format checks on
  the new test pass.
- After the fix, all three standalone startup regressions passed in 59.64
  seconds, without AGX environment settings or simulation imports. Added an
  explicit add-or-override task argument so configuration display remains
  independent of dataset metadata when the task-path MR is merged. The final
  regression passed all three cases in 54.00 seconds, with clean child stderr.
  Log: local_only/startup-fixed-standalone-pytest.txt.
- Existing LeRobot dataset, run-directory, training-config, CLI-startup, and
  async-playback selection: 50 passed in 61.83 seconds. Log:
  local_only/startup-related-pytest.txt. The process emitted the previously
  observed AGX SWIG EulerAngles leak message at shutdown.
- The first combined selection crashed during test collection: existing
  training-config tests imported processor dependencies before existing playback
  tests imported datasets. The changed wrapper had not been reached. Kept this
  broader upstream limitation out of the production fix; collected the existing
  dataset tests first, matching their normal full-suite order. The standalone
  startup regression still runs in independent fresh processes. Initial log:
  local_only/startup-fixed-pytest.txt.
- Pyright 1.1.414 using this worktree's interpreter for both runs: branch at
  base 2616ea24 plus this change (437 files), and current main at 218b9f82 (436
  files), both report 16 errors and zero warnings. Normalized comparison of
  relative paths, severity, rule, and message finds zero introduced or resolved
  diagnostics. Reports: local_only/pyright-startup-{branch,main,comparison}.json.
- Final scoped Ruff lint and formatting checks on both changed Python files
  pass, as does git diff --check. Only the wrapper, new startup test, release
  note, and this plan are changed. All changes remain uncommitted.
- Environment: Python 3.12.10, LeRobot 0.6.1, PyArrow 24.0.0, torch 2.10.0,
  torchvision 0.25.0, SciPy 1.16.3, Transformers 5.5.4.
- Prior investigation reproduced the native failure using torchvision,
  scipy.optimize, and pyarrow.dataset alone. Reversing the order to load
  PyArrow first succeeds. Main and the artifact-paths MR both reproduced using
  the same environment; in-memory import reordering allowed all three recipes
  to display their resolved configurations on both revisions.

## Decisions

- This is an application workaround for bundled mimalloc startup behavior on
  Windows, not a modification to the allocator or a dependency upgrade.
- PyArrow 24 pins mimalloc 3.2.7. Its initial Windows TLS lookup assumes slot 63
  is empty; the failing import sequence occupies it. A standalone Windows API
  probe also reproduced the crash when that slot contained a non-NULL value.
- Keep the existing metadata import and public wrapper helpers; change only
  when that dependency is loaded. Do not install or replace packages.
- Check native-crash text as well as the subprocess exit code: an experiment
  with ARROW_DEFAULT_MEMORY_POOL=system exited zero but emitted a native fault.
- Suppress Windows crash popups in the diagnostic subprocess, retaining
  faulthandler output for failed tests. This is test-only behavior.
- No commits, pushes, merges, policy training, or edits to decision-log.md.
- Original investigation logs are in the artifact-paths worktree's ignored
  local_only/lerobot-windows-startup-investigation-2026-10-29.txt.

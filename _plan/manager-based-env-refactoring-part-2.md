# ManagerBasedEnv Refactoring - Part 2

## Goal

Clarify responsibilities in `ManagerBasedEnv.reset()` and `step()` through three
small, behavior-preserving extractions. Judge the result by whether lifecycle
ordering and ownership are easier to understand, rather than function length.

This is a follow-up to `_plan/manager-based-env-refactoring.md`; its completed
work and lifecycle contracts remain the baseline.

## Implementation Steps

### 1. Extract step reporting and logging

**Status:** Complete.

Implemented `_update_step_extras()` at the existing reporting position, keeping
termination-manager metric capture and returned metadata snapshots in `step()`.
Added behavior-level coverage for merge precedence, retained metadata, and a
missing nested log. Added a change fragment for this extraction.

Verification passed: `uv run pytest tests/test_manager_based_env.py` (41 tests,
including termination and metadata snapshot coverage), `uv run ruff check`,
`uv run ruff format`, `uv run pyright` (zero errors), and `git diff --check`.

- Add `_update_step_extras(terminated: bool, truncated: bool) -> None` to
  `ManagerBasedEnv`.
- Move the contiguous final reporting block into it: reward and curriculum
  metric snapshots, episode/lifetime counters, termination flags, and flattening
  `extras["log"]` into `extras`.
- Call it at the block's current position, after command computation and the
  observation cache/action-source updates.
- Keep attaching `extras` to `info` and deep-copying the returned metadata in
  `step()`. The helper updates existing environment bookkeeping in place.
- Preserve update order and collision precedence: the nested log is merged last.
  Preserve retained completed-episode metadata and the existing conditional
  handling of a missing nested log.
- Keep termination-manager metric capture at its current earlier position,
  before teleoperation termination is applied. Do not combine it with this
  helper or change the distinction between manager and teleoperation termination.

**Verification:** Run the existing environment metric and metadata snapshot
tests, including manager-detected versus teleoperation-only termination, caller
mutation isolation, and terminal-step metadata surviving a subsequent reset.
Extend behavior-level coverage only where it does not already establish these
contracts; avoid tests that merely assert that the new helper was called.

### 2. Extract step overlay construction

**Status:** Complete.

Implemented `_update_step_overlay()` and retained its render-only call inside
the decimation loop. Action processing/application and idle/reset overlays keep
their existing lifecycle positions and conditions. Updated the branch change
fragment.

Extended the sensor/physics timing matrix to verify complete overlay payloads,
keybinding info, active-term read order and tick/counter state, and sensor
freshness at those reads. It also checks that idle calls omit active terms and
ticks without a render request do not read them. Existing action call counts,
render flags, counters, and cached idle observations remain covered.

Verification passed: `uv run pytest tests/test_sensor_timing.py
tests/test_manager_based_env.py` (82 tests), `uv run ruff check`,
`uv run ruff format` (484 files unchanged), `uv run pyright` (zero errors), and
`git diff --check`.

- Add `_update_step_overlay(keybind_info: Sequence[str] | None) -> None`, using
  the appropriate `Sequence` import.
- Move construction and delivery of the action-path `StepContext` into it,
  including active action, observation, and reward terms and keybinding info.
- Call it only when `_advance_physics()` returns true inside the existing
  decimation loop.
- Keep action conversion/processing once per policy step and action application
  before each physics tick explicit in `step()`.
- Preserve overlay timing within the loop, before post-step manager evaluation.
  Do not introduce extra manager reads on ticks without a render request.
- Keep the idle and reset overlay paths unchanged: they deliver keybinding info
  without the active manager term lists and have different update conditions.

**Verification:** Use the existing sensor/physics timing tests across decimation
and render-interval configurations, including mixed idle/action calls. Check
overlay payloads and active-term read timing if existing coverage only checks
counts. Preserve action processing/application counts, render flags, counters,
and idle observation-history behavior.

### 3. Extract reset scene preparation

**Status:** Complete.

Implemented `_reset_scene_state() -> ResetRelaxationResult` with the existing
scene reset, reset event application, scene-owned relaxation, and sensor-cache
invalidation order. Its successful-return contract documents that completion
follows the configured relaxation policy and does not require stability.
Logging, curriculum computation, explicit manager resets, teleoperation reset,
counter reset, observation initialization, and dt=0 evaluations retain their
existing positions in `reset()`. Updated the branch change fragment.

Extended reset ordering coverage to include an unstable relaxation result and
exceptions from each scene-preparation stage. Failures propagate unchanged and
prevent subsequent preparation, relaxation logging, and manager resets. Existing
tests cover sensor invalidation, stateful reward/cost baselines, completed-episode
curriculum state, counters during relaxation and manager resets, and exactly one
initial observation-history sample at episode step zero.

Verification passed: the final focused suite below (89 tests),
`uv run ruff check`, `uv run ruff format` (484 files unchanged),
`uv run pyright` (zero errors), and `git diff --check`.

- Add `_reset_scene_state() -> ResetRelaxationResult`, importing the existing
  result type.
- Move these operations into it in their current order: `scene.reset()`, reset
  event application, scene-owned relaxation, then sensor-cache invalidation.
- Return the relaxation result. Keep its logging in `reset()` at the existing
  position, before manager bookkeeping resets.
- Document the successful-return contract: reset events have been applied, the
  scene's relaxation phase has completed, and sensor caches are invalidated for
  initial consumers. Completion retains the existing relaxation policy; it does
  not introduce a new requirement that the result report stability.
- Keep this coordination on `ManagerBasedEnv`, since it spans scene and event
  manager responsibilities. Relaxation mechanics remain scene-owned.
- Leave curriculum computation before the helper. Keep the explicit manager
  reset order, teleoperation reset, counter reset, observation initialization,
  and `dt=0` reward/cost evaluation visible afterward in `reset()`.
- Preserve exception propagation and the existing distinction between relaxation
  ticks and ordinary environment physics/policy counters.

**Verification:** Run reset ordering and relaxation tests, sensor invalidation
coverage, stateful reward/cost baseline tests, and counter lifecycle coverage.
Verify curriculum sees completed-episode state, manager resets see settled state
and completed counters, and observation history initializes exactly once at
episode step zero.

## Verification

For each step, run the relevant existing tests and extend them only for material
coverage gaps. Before implementation checks, confirm `.venv` exists and AGX is
sourced (`AGX_DIR` is set); follow repository setup instructions if needed.

After all three steps:

```bash
uv run ruff check
uv run ruff format
uv run pyright
uv run pytest tests/test_manager_based_env.py tests/test_sensor_timing.py tests/test_reset_relaxation.py tests/test_manager_based_env_seed.py
git diff --check
```

Run additional tests if changes or failures reveal concerns beyond that focused
suite. Any modified tests owning AGX resources must register cleanup immediately
with `CleanupStack`, following the repository ownership rules.

## Decisions

- Implement exactly these three extractions; do not add a general `_post_step()`
  method, generic manager registry, new runtime class, or new configuration.
- Keep lifecycle ordering explicit at the call sites wherever it is the central
  environment contract. Keep `_advance_physics()` unchanged.
- Preserve signatures and results of the public reset/step API, metadata snapshot
  behavior, metric names/units, cost-info conditions, and observation buffers.
- Keep reset's manager loop explicit; observation reset intentionally occurs
  after the other managers and episode counter reset.
- Step 3 has a smaller readability benefit than steps 1 and 2. Assess its result
  against the named scene-preparation postcondition, without expanding its scope
  to make the extraction appear more substantial.
- Keep this plan updated with implementation status and verification results.
  Update relevant documentation and the branch's change fragment as appropriate
  during implementation; do not edit `decision-log.md` or `releaselog.md`.

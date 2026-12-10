# Plan: ManagerBasedEnv Refactoring

## Goal

Address the six suggestions from the `ManagerBasedEnv` branch review as six separate, independently verifiable implementation steps. Fix initialization, cleanup, episode counters, and returned metadata, then simplify the boundaries between the environment, managers, and scene.

This plan records the findings and acceptance criteria from the review of `refactor/manager-based-env` at `b6d3c3ba`.

Status: tasks 1–6 are implemented and verified. Final full-suite verification passed: 1983 tests passed, one skipped; project-wide Pyright and Ruff checks pass. Checkboxes track implementation and verification, independent of Git commit status. Update the checkboxes and any changed decisions before committing each completed task, together with its code, regression tests, relevant documentation, and change-fragment updates.

## Implementation Steps

Implement in the following order. Do not split tests or documentation into later cleanup commits; every fix should be reviewable and pass its own checks.

### 1. Make environment cleanup exception-safe

- [x] Implement and verify fix.

**Commit:** `Make environment construction and cleanup exception-safe`

**Commit body:**

```text
Register cleanup as resources are acquired so failed environment construction closes completed scene objects and attempts simulation teardown. Roll back completed scene entities when later scene construction fails.

Attempt every cleanup stage even when an earlier stage raises, retain earlier failures in exception chains, and release environment-held references after teardown attempts. Make environment close idempotent.

Use the base-class singleton for ownership checks and release across SimulationContext subclasses.

Add regression coverage for construction and cleanup failures, successful context reuse, and external-context ownership. Verify native cleanup error propagation in isolated subprocesses and document the cleanup contract.
```

**Review finding:** medium2. **Dependencies:** none.

**Motivation:**

A scene or manager construction failure leaves the process-global simulation context alive, preventing another environment from being created. Cleanup also stops if an earlier close call raises, and calling `close()` twice fails after manager attributes have been deleted. Explicit cleanup ownership is needed to release resources on both successful and failed initialization.

**Changes:**

- Register cleanup immediately after acquiring the simulation context and scene, using `CleanupStack`, an `ExitStack` subclass that retains earlier failures across nested cleanup calls. Reuse that ownership for successful environment teardown and failed-construction rollback.
- Preserve cleanup order: disable command debug visualization, close scene-owned objects, then close the simulation context. Register command cleanup only once the command manager exists.
- Handle failure inside `InteractiveScene` construction too: initialize cleanup state before building entities and close successfully constructed entities if later scene setup fails. The scene owns that rollback; the environment must not discover or interpret partially constructed assets.
- Add explicit closed state. Repeated environment `close()` must be harmless, including after an earlier close raised. Attempt later cleanup stages even when an earlier stage fails, and release constructed manager references.
- Preserve useful exceptions and their causes; do not swallow failures or call the normal fully initialized close path on an incomplete environment. Keep direct `SimulationContext` ownership checks for externally supplied contexts.
- Preserve the existing `SimulationContext.close()` behavior: native cleanup errors propagate directly, and `_sim` and `_singleton` are cleared only if cleanup returns normally. This is existing behavior to retain, not a new change. The proposed failed-state machinery was reverted.
- Update the [resource teardown reference](../docs/reference/teardown.md) to describe rollback and failure behavior.

**Acceptance tests:**

- Real-context integration tests inject scene and manager construction failures; after successful native cleanup, the singleton is cleared and a new environment can be constructed.
- Native cleanup errors and interruptions propagate unchanged, leaving `_sim` and the singleton reservation intact. Isolate these tests in subprocesses so the suite does not need to retry unconfirmed cleanup.
- Failure after creating a scene entity closes that entity before the context.
- Inject failures in command and scene cleanup; later stages still run and the failure remains observable. Existing successful close order remains covered.
- Repeated `close()` does not repeat callbacks or raise missing-attribute errors.
- Base and subclass contexts share one singleton reservation, even when a subclass shadows `_singleton`. Closing either owner releases the base-class reservation and allows a new base context; rejected constructors must not reach native initialization.

**Primary files:** `manager_based_env.py`, `scene/interactive_scene.py`, and, if needed for reliable singleton release, `sim/simulation_context.py` under `agxcave/agxenvs/`; the shared helper in `agxcave/agxenvs/utils/cleanup.py`; `tests/test_cleanup.py`, `tests/test_manager_based_env.py`, `tests/test_interactive_scene.py`, `tests/test_simulation_context.py`, and `tests/test_init_and_close_env.py`.

### 2. Initialize environment buffers before manager terms

- [x] Implement and verify fix.

**Commit:** `Initialize environment buffers before manager construction`

**Commit body:**

```text
Initialize environment state before constructing managers so term constructors and observation shape inference can read zeroed counters and logging state. Preserve manager dependency order and let H1 gait observations read step_count directly.

Add real-environment regression coverage for function and class-based observations and H1 gait initialization. Verify with 84 targeted tests, repository Ruff checks, and targeted Pyright checks.
```

**Review finding:** medium1. **Dependencies:** commit 1 provides reliable cleanup for failing-constructor regression tests.

**Motivation:**

Observation construction executes terms to infer their shapes before environment buffers exist. A term reading `env.step_count` therefore raises `AttributeError`, and other terms can encounter missing counters or `extras`. Initializing this state first gives terms a reliable construction contract and removes the need for fallbacks such as the H1 gait helper's attribute lookup.

**Changes:**

- Run `_initialize_buffers()` before `_initialize_managers()` so term constructors and observation shape inference can read counters and `extras`.
- Retain the explicit manager dependency order, including reward before curriculum and command/action/curriculum before observation.
- Replace the H1 gait helper's `getattr(env, "step_count", 0)` with a direct read of the now-guaranteed attribute.

**Acceptance tests:**

- Construct a real environment whose observation reads `step_count`, `total_step_count`, `_sim_step_count`, and `extras` during shape inference. It sees zero counters and initialized logging state.
- A class-based term constructor can read the same initial state.
- H1 gait observations still initialize correctly; existing seeding and manager dependency tests pass.

**Primary files:** `agxcave/agxenvs/manager_based_env.py`, `agxcave/agxtasks/locomotion/mdp/observations.py`, `tests/test_manager_based_env.py`, and `tests/test_locomotion_gait_curriculum.py`.

### 3. Remove redundant episode buffer and clarify counter lifecycle

- [x] Implement and verify fix.

**Commit:** `Keep environment episode counters consistent`

**Commit body:**

```text
Remove the unused ManagerBasedEnv episode_length_buf and use step_count as the sole episode-length counter. Preserve the Safe-RL wrapper's independent vector buffer.

Centralize counter updates so episode and lifetime policy counts advance before post-step manager evaluation. Clear episode progress after completed-episode callbacks and before observation history initialization; preserve lifetime counters across resets.

Add real-environment regression coverage for decimation, idle ticks, reset-time physics, callback counter visibility, terminal steps, and observation history. Correct reset lifecycle documentation and verify with 92 focused tests, repository Ruff checks, and targeted Pyright checks.
```

**Review finding:** medium3. **Dependencies:** commit 2 establishes initialized counter state before all manager consumers.

**Motivation:**

`episode_length_buf` duplicates `step_count`, stays zero during stepping, and changes shape on reset. Repository history shows its last production readers migrated to `step_count` in `5eb31066` (2026-04-29). The user requested removing it rather than maintaining a compatibility mirror.

**Changes:**

- Remove `ManagerBasedEnv.episode_length_buf` and its fixture assignments/assertions. Keep `step_count` as the sole episode-length counter; the Safe-RL wrapper owns a separate vector buffer and retains it.
- Centralize policy-counter advancement and episode reset in small explicit methods. Advance `step_count` and `total_step_count` before post-step manager evaluation; clear episode progress after completed-episode callbacks and before observation-history initialization.
- Preserve `_sim_step_count` as lifetime ordinary physics ticks and `total_step_count` as lifetime action-bearing policy steps. Reset relaxation contributes to neither; idle calls advance only the physics counter.
- Correct the [reset reference](../docs/reference/reset.md), including the reset diagram, to show that observation reset and history initialization follow other manager resets and episode-counter clearing. Document the removed attribute and migration to `step_count`.

**Counter timing behavior change:**

Previously, `total_step_count` advanced after post-step manager evaluation. It now advances alongside `step_count`, after physics completes and before observations, termination, rewards, costs, and command updates. Terms reading it therefore see the current completed step rather than the previous count, potentially crossing scheduling thresholds one step earlier. Returned counts and reset-time curriculum behavior are unchanged after successful steps. If post-step evaluation raises, both counters remain advanced because physics has already completed; previously only `step_count` had advanced.

Existing regression tests verify the new counter visibility during observations, termination, and reward evaluation. The exception-path consequence follows from the update ordering but has no dedicated regression test; add a focused test if this is later formalized as an exception-recovery contract.

**Acceptance tests:**

- Use real environment action steps to verify episode and lifetime policy counts, logged metadata, and counter visibility during observations, termination, and reward evaluation.
- Cover multiple decimations, idle calls, and a second reset. Lifetime counters survive reset; completed-episode callbacks see old episode counts, and initial observations see zero.
- Exercise physics stepping during scene-owned reset relaxation without advancing environment counters.
- Keep existing curriculum, settled-baseline, and observation-history ordering tests, including exactly one initial history sample. Update existing tests to use the sole episode counter without removing tests.

**Primary files:** `agxcave/agxenvs/manager_based_env.py`, `tests/test_manager_based_env.py`, `tests/test_locomotion_gait_curriculum.py`, `tests/test_observation_manager.py`, and relevant fixtures in `conftest.py`.

### 4. Expose manager metrics through public APIs

- [x] Implement and verify fix.

**Commit:** `Expose manager metrics through public snapshot APIs`

**Commit body:**

```text
Add side-effect-free metric snapshots to the manager API and replace private reward, termination, and curriculum storage reads in environment logging. Managers own metric names and units; the environment retains reporting timing.

Add a private reset-metric hook, keeping reset snapshots separate from public step snapshots. Reward reset snapshots contain episode sums; termination and curriculum reuse their public snapshot formatting. Preserve metric units, cost-info behavior, and teleoperation termination timing.

Cover empty managers, repeated reads, snapshot mutation, term lifecycle state, and environment integration. Verify with 101 focused tests, repository Ruff checks, and targeted Pyright checks.
```

**Review finding:** medium5. **Dependencies:** none beyond the preceding fixes; this supplies the metric boundary used by commit 5.

**Motivation:**

Environment logging reads private reward, termination, and curriculum storage and repeats metric formatting already present in manager reset methods. Changes to manager internals or metric units therefore require coordinated edits in the environment. Public snapshot APIs let managers own their metrics while the environment remains responsible for combining results.

**Changes:**

- Add a side-effect-free `get_step_metrics() -> dict[str, float]` contract to `ManagerBase`, with an empty default. Implement it for reward, termination, and curriculum managers.
- Add `_get_reset_metrics() -> dict[str, float]` alongside it, also with an empty default. Base reset returns this snapshot; reward, termination, and curriculum reset implementations capture it before clearing state or resetting terms. Keep reset-specific collection private and use the public `get_step_metrics()` name for step snapshots.
- Let each manager own metric names, values, and units. Return fresh dictionaries so callers cannot alter internal manager bookkeeping.
- Replace environment access to `_term_dones`, `_term_names`/`_step_reward`, and `_curriculum_state` with these APIs. The environment still decides when to include terminal metrics and supplies its own counters and episode flags.
- Preserve existing metric prefixes and units: `Step_Reward/*` remains weighted reward rate, while `Episode_Reward/*` remains the time-integrated episode sum.
- Reuse pure metric formatting where reset already reports the same values; keep reset side effects separate from snapshot reads.
- Preserve configured-but-empty versus absent cost-info behavior and current teleoperation termination behavior.

**Acceptance tests:**

- Cover active and empty managers, metric keys, weighted reward-rate units, termination flags, and curriculum values.
- Repeated metric reads do not evaluate terms, clear sums, reset terms, or alter command/curriculum state. Mutating a returned mapping leaves managers intact.
- Reset snapshots obey the same independence and side-effect rules; base reset dispatches to the private hook, and reward reset returns episode sums captured before clearing accumulators.
- Environment metrics still work with SB3 callback consumers and existing cost configuration tests.

**Primary files:** `agxcave/agxenvs/manager_based_env.py`, `agxcave/agxenvs/managers/{manager_base,reward_manager,termination_manager,curriculum_manager}.py`, `tests/test_term_managers.py`, `tests/test_manager_based_env.py`, and `tests/test_sb3_callbacks.py`.

### 5. Return independent logging snapshots

- [x] Implement and verify fix.

**Commit:** `Return independent environment info snapshots`

**Commit body:**

```text
Snapshot returned reset, action-step, and idle-step metadata so later environment updates and caller mutations cannot alter retained transition info. Copy nested logs and mutable teleoperation metadata while preserving observation buffers and internal curriculum bookkeeping.

Document completed-episode reset metrics and their existing carry-forward behavior. Cover terminal info surviving immediate reset, initial curriculum state, logging mutation, and mutable keybindings and action arrays on all return paths.

Verify with 112 focused tests, repository Ruff checks, and targeted Pyright checks.
```

**Review finding:** medium4. **Dependencies:** commit 4 supplies fresh manager metrics; commit 3 establishes reliable episode metadata.

**Motivation:**

Every returned `info["extras"]` references the same mutable environment dictionary. Taking another step changes previously returned episode lengths, and resetting replaces the nested log visible through earlier results. Callers retaining transition metadata, including across an automatic reset, need a snapshot that continues to describe the transition when it was returned.

**Changes:**

- Separate assembly of returned `info` from internal `self.extras` bookkeeping. Return fresh dictionaries, including an independent nested `log` and copies of mutable metadata such as keybinding lists and teleoperation action arrays.
- Preserve the existing curriculum contract: completed-episode metadata remains readable through `env.extras` when curriculum computes, before episode state is cleared. An initial reset has no completed episode.
- Preserve the existing metric keys, cost-info rules, and episode-metric carry forward behavior. Document which reset metrics describe the previous episode; changing reporting frequency is a separate concern.
- Snapshot only returned metadata. Do not deep-copy environment objects or the observation/history tensors as part of logging.
- Keep the idle-step info contract, including omission of action-step extras, while ensuring any returned mutable teleoperation metadata is independent.

**Acceptance tests:**

- Retain reset, ordinary step, and terminal step results across more steps and resets; their top-level and nested logging values remain unchanged.
- Mutating returned logging dictionaries does not affect the environment or later results. Include representative mutable teleoperation metadata.
- Verify a terminal step followed immediately by reset, matching vector-wrapper auto-reset behavior: final metadata survives and curriculum sees the completed episode exactly as before.
- Keep SB3 callback/wrapper, LeRobot environment, and curriculum tests passing.

**Primary files:** `agxcave/agxenvs/manager_based_env.py`, `tests/test_manager_based_env.py`, `tests/test_sb3_wrappers.py`, `tests/test_sb3_callbacks.py`, and `tests/test_locomotion_gait_curriculum.py`.

### 6. Share physics stepping and scene sensor lifecycle methods

- [x] Implement and verify fix.

**Commit:** `Share environment physics stepping and scene sensor updates`

**Commit body:**

```text
Share idle and action physics ticks through _advance_physics(), retaining context-timestep sensor updates, render cadence, and caller-owned overlay updates. Keep action processing once per policy step and action application before each decimated tick.

Move sensor updates and cache invalidation behind InteractiveScene lifecycle methods. Reuse sensor reset during scene reset and after scene-owned reset relaxation without advancing lifetime environment counters.

Extend regression coverage for mixed idle/action timing, multiple decimations, rendering, lazy sensor sampling, reset clocks, and idle observation-history preservation. Update reset fixtures, architecture documentation, and the branch change fragment.

Verify with 157 focused tests and the full suite (1983 passed, one skipped), project-wide Pyright, and repository Ruff checks.
```

**Review finding:** low1. **Dependencies:** commit 3's counter behavior and the preceding lifecycle/logging tests provide a baseline for this structural change.

**Motivation:**

Idle and action paths duplicate physics-counter advancement, render scheduling, simulation stepping, and sensor updates. The environment also iterates scene sensors directly to invalidate their caches after relaxation. Timing and sensor lifecycle changes must therefore be kept consistent across several locations. A shared tick and scene-owned sensor methods give these operations clear owners.

**Changes:**

- Add explicit `InteractiveScene.update_sensors(dt)` and `reset_sensors()` methods. Use them for ordinary physics ticks and post-relaxation sensor-cache invalidation, and reuse the reset method within scene reset.
- Extract `_advance_physics() -> bool` to advance the lifetime physics counter, calculate render cadence, step the context, and update sensors with the actual context `dt`. Return whether rendering was requested for that tick; retain `should_render` as the local flag name.
- Keep action application before simulation stepping, outside the shared helper. Keep action processing once per policy step and action application once per decimated tick.
- Preserve one physics tick for idle calls and `decimation` ticks for action calls. Keep overlay policy with the caller: idle calls refresh it every tick; action calls refresh it only on rendered ticks.
- Keep reset relaxation under scene ownership; routing it through the ordinary environment tick would change lifetime counters and sensor behavior.

**Acceptance tests:**

- Extend sensor-timing tests across idle/action calls, multiple decimations, and disabled/enabled rendering. Sensor clocks use context `dt`, even when it differs from the task config.
- Assert action process/apply counts, physics-step counts, render flags, and overlay-update counts.
- Idle calls preserve cached observations and do not append history, evaluate rewards/costs, or advance policy counters. Relaxation still resets sensor caches before initial observations and manager baselines are collected.

**Primary files:** `agxcave/agxenvs/manager_based_env.py`, `agxcave/agxenvs/scene/interactive_scene.py`, `tests/test_sensor_timing.py`, `tests/test_interactive_scene.py`, `tests/test_manager_based_env.py`, and the reset fixture in `conftest.py`.

## Verification

The review baseline was 57 passing targeted tests, repository-wide Ruff checks, and clean Pyright results on the branch's changed Python files. New regression tests are required for the behavior introduced by each commit; retain existing tests and their meaningful assertions.

Before runtime checks, ensure `.venv` exists and `AGX_DIR` is set. If AGX has not been sourced, source the local AGX Dynamics environment before running pytest. Use real AGX objects for integration tests and fakes implementing the same methods for orchestration tests.

For each commit, run its focused tests and check the changed Python files with Pyright. Run repository lint/format checks before handing off code:

```bash
uv run ruff check
uv run ruff format
```

Use the relevant subset of these tests for each fix, rather than rerunning all of them after unrelated changes:

```bash
uv run pytest tests/test_manager_based_env.py tests/test_init_and_close_env.py tests/test_interactive_scene.py
uv run pytest tests/test_manager_based_env_seed.py tests/test_manager_based_env_cfg.py tests/test_locomotion_gait_curriculum.py
uv run pytest tests/test_manager_base.py tests/test_term_managers.py tests/test_observation_manager.py
uv run pytest tests/test_sensor_timing.py tests/test_reset_relaxation.py tests/test_scene_registries.py
uv run pytest tests/test_sb3_callbacks.py tests/test_sb3_wrappers.py tests/test_lerobot_environment.py
```

After implementing all six steps, run the full suite and project typing checks once:

```bash
uv run pytest
uv run pyright
```

Record results and any unrelated pre-existing failures in this plan. Update `changes/refactor-manager-based-env-from-interactive-scene.md` alongside relevant fixes, following change-fragment formatting; do not edit `releaselog.md`.

The dated results below are historical records. Earlier references to pending full-suite checks were resolved by the final verification recorded under task 6.

### Task 1 results (2026-11-19)

- `uv run pytest tests/test_cleanup.py tests/test_manager_based_env.py tests/test_interactive_scene.py tests/test_simulation_context.py tests/test_scene_registries.py tests/test_init_and_close_env.py --tb=short`: **160 passed** in 32.67 seconds. One existing Gymnasium deprecation warning for `agxcave/Rock-Capturing-Easy-v0`.
- `uv run ruff check` and `uv run ruff format`: passed; all 484 Python files already formatted.
- Pyright on the four changed/new production modules and four changed/new test modules: **0 errors, 0 warnings**.
- Regression coverage includes failed scene/manager/space construction, cleanup continuing after multiple failures, exception chains retaining original errors and interrupts, repeated close calls, context reuse after successful native teardown, and protection of existing/external contexts.
- The initial regression runs exposed lost exception context in nested standard `ExitStack` callbacks. `CleanupStack` addresses this explicitly; its tests also verify that transferring ownership does not prematurely execute callbacks.
- Updated `docs/architecture.md` and the branch change fragment. The full suite remains scheduled after the six fixes; this task used the scoped suite above.

### Task 1 native cleanup handling (2026-11-20)

- Corrected the initial recovery assumption: the previous failure test raised only after real native cleanup had succeeded, which did not establish safe recreation following failed native teardown.
- The additional failed-state guards were reverted at the user's request. Native cleanup errors propagate directly, and `_sim` and the singleton are cleared only on successful cleanup, as before the refactor.
- Failure tests inject errors before any real native cleanup and run in isolated subprocesses. They verify error propagation and retained ownership without claiming recovery from failed native teardown. Successful cleanup still releases ownership and allows a new context.
- After reverting the guards, `uv run pytest tests/test_simulation_context.py tests/test_manager_based_env.py tests/test_cleanup.py --tb=short` reported **62 passed** in 11.86 seconds. Repository-wide Ruff check/format and targeted Pyright checks passed.
- Added parametrized singleton regression coverage for base/subclass ownership, subclass-local singleton shadowing, and context recreation after subclass closure. `uv run pytest tests/test_simulation_context.py --tb=short`: **30 passed**. Repository-wide Ruff check/format and Pyright on the updated test module passed.

### Task 2 results (2026-11-23)

- Moved buffer initialization before manager construction without changing manager dependency order. H1 gait phase now reads `env.step_count` directly.
- Added real-environment regression tests for observation shape inference and class-based observation term construction reading zero `step_count`, `total_step_count`, and `episode_length_buf` plus empty `extras`. Added real-environment construction coverage for the H1 gait phase and stance observations with the walking curriculum.
- `uv run pytest tests/test_manager_based_env.py tests/test_manager_based_env_seed.py tests/test_manager_based_env_cfg.py tests/test_locomotion_gait_curriculum.py tests/test_init_and_close_env.py --tb=short`: **84 passed** in 30.76 seconds. One existing Gymnasium deprecation warning for `agxcave/Rock-Capturing-Easy-v0`.
- Repository-wide `uv run ruff check` and `uv run ruff format`: passed; all 484 Python files already formatted. `uv run pyright agxcave/agxenvs/manager_based_env.py agxcave/agxtasks/locomotion/mdp/observations.py tests/test_manager_based_env.py tests/test_locomotion_gait_curriculum.py`: **0 errors, 0 warnings**.
- The full suite remains scheduled after all six fixes.

### Task 3 results (2026-11-23)

- Removed `ManagerBasedEnv.episode_length_buf`, its fixture assignments, and duplicate-counter assertions. Existing tests remain and verify `step_count`; the Safe-RL wrapper's independent buffer remains intact.
- Added explicit advancement/reset methods. Both action counters advance before post-step manager evaluation; completed-episode callbacks retain the old episode count until initial observation/history setup.
- Real-environment regression coverage uses decimation 1 and 4, a terminal action step, an idle tick, two resets, and real physics ticks injected into the scene-owned relaxation phase. It verifies counter/log values, lifetime preservation, zero initial episode progress, and exactly one initial observation sample with history refreshed on reset.
- `uv run pytest tests/test_manager_based_env.py tests/test_locomotion_gait_curriculum.py tests/test_observation_manager.py tests/test_sensor_timing.py tests/test_reset_relaxation.py --tb=short`: **92 passed** in 9.29 seconds.
- Repository-wide `uv run ruff check` and `uv run ruff format`: passed; 484 files formatted. `git diff --check`: passed.
- `uv run pyright --pythonpath .venv/bin/python agxcave/agxenvs/manager_based_env.py tests/test_manager_based_env.py tests/test_locomotion_gait_curriculum.py conftest.py`: **0 errors, 0 warnings**. Explicit interpreter selection resolved an environment-discovery failure in a default Pyright invocation.
- Updated `docs/reset.md`, `docs/architecture.md`, and the branch change fragment. Full-suite verification remains scheduled after all six fixes.

### Task 4 results (2026-11-23)

- Added `ManagerBase.get_step_metrics()` with an empty default and reward, termination, and curriculum implementations returning fresh flat dictionaries. Removed all private manager storage reads from `ManagerBasedEnv`.
- Termination and curriculum reset methods reuse the pure snapshot formatting. Reward snapshots intentionally include only `Step_Reward/*` weighted rates; reset continues to report integrated `Episode_Reward/*` sums, preserving reporting frequency.
- Added regression coverage for empty managers, pre-compute values, repeated reads, caller mutation, reward rates at multiple dt values including zero, preserved episode sums and termination flags, and stateful term compute/reset counts. Real-environment tests cover logging values and manager-detected versus teleoperation-only termination using `CleanupStack` for ownership.
- `uv run pytest tests/test_manager_base.py tests/test_term_managers.py tests/test_manager_based_env.py tests/test_sb3_callbacks.py tests/test_locomotion_gait_curriculum.py --tb=short`: **99 passed** in 15.36 seconds, including existing absent/empty/configured cost-info coverage.
- Corrected a test reward callback to return a tensor as required by `RewardTermCfg`; reran `uv run pytest tests/test_manager_based_env.py -k step_uses_public_metric_snapshots --tb=short`: **2 passed** in 7.69 seconds.
- Repository-wide `uv run ruff check` and `uv run ruff format`: passed; all 484 files already formatted. Targeted Pyright with `--pythonpath .venv/bin/python` on all eight changed Python modules: **0 errors, 0 warnings**. `git diff --check`: passed.
- Updated manager API docstrings and the branch change fragment. Full-suite verification remains scheduled after all six fixes.

### Task 4 reset-metric hook (2026-11-23)

- Added an empty `_get_reset_metrics()` default alongside `get_step_metrics()` in `ManagerBase`; base reset returns the private hook's result. Reward reset captures episode sums through the hook, while termination and curriculum reset hooks delegate to their public snapshots because both reporting contexts use the same values.
- Clarified public snapshots as step reporting and private snapshots as reset reporting. Documented the distinction and expanded tests for empty defaults, base reset dispatch, mutation independence, preserved accumulators, and capture-before-clear behavior.
- `uv run pytest tests/test_manager_base.py tests/test_term_managers.py tests/test_manager_based_env.py tests/test_sb3_callbacks.py tests/test_locomotion_gait_curriculum.py --tb=short`: **101 passed** in 15.04 seconds.
- Repository-wide `uv run ruff check` and `uv run ruff format`: passed; all 484 files already formatted. Targeted Pyright with `--pythonpath .venv/bin/python` on the four updated manager modules and two test modules: **0 errors, 0 warnings**. `git diff --check`: passed. Full-suite verification remains scheduled after all six fixes.
- Finalized the public method name as `get_step_metrics()` across manager implementations, environment callers, tests, and documentation. Re-ran the same focused suite after the rename: **101 passed** in 11.96 seconds. Repository-wide Ruff check/format, targeted Pyright on all eight changed Python modules, and `git diff --check` passed. No references to the old method name remain in the package, tests, docs, plan, or change fragments.

### Task 5 results (2026-11-23)

- Deep-copy only the assembled `info` at all three return paths: reset, action step, and idle step. Nested logging dictionaries, keybindings, and teleoperation action arrays become independent snapshots; observations/history and internal `env.extras` bookkeeping retain their existing behavior.
- Added real-environment regression coverage retaining initial-reset, ordinary-step, terminal-step, and subsequent-reset results across later steps and resets. Immediate reset preserves terminal metadata, while curriculum sees completed-episode metadata with a fresh nested log; initial reset has no completed-episode fields.
- Added caller/device mutation tests for reset, action, and idle metadata. Tests verify independent nested dictionaries and mutable teleoperation lists/arrays, unchanged internal state after caller mutation, independent later results, and omission of extras on idle steps.
- Documented previous-episode reset metrics and carry forward, including retained top-level episode metadata in reset results. Updated the branch change fragment.
- `uv run pytest tests/test_manager_based_env.py tests/test_sb3_wrappers.py tests/test_sb3_callbacks.py tests/test_locomotion_gait_curriculum.py tests/test_lerobot_environment.py --tb=short`: **112 passed** in 16.71 seconds.
- Repository-wide `uv run ruff check` and `uv run ruff format`: passed; all 484 files already formatted. `uv run pyright --pythonpath .venv/bin/python agxcave/agxenvs/manager_based_env.py tests/test_manager_based_env.py`: **0 errors, 0 warnings**. `git diff --check`: passed. Full-suite verification remains scheduled after task 6.

### Task 6 results (2026-11-23)

- Added `InteractiveScene.update_sensors(dt)` and `reset_sensors()`. Scene reset and environment post-relaxation cache invalidation reuse the reset method; ordinary physics ticks use the update method with the context timestep.
- Extracted `_advance_physics() -> bool` for lifetime physics counting, render scheduling, context stepping, and sensor updates. It returns the `should_render` flag passed to the context, indicating a render request. Action processing/application and idle/action overlay policies remain with the caller. Reset relaxation remains scene-owned.
- Expanded timing regression coverage across decimations 1, 4, and 5 and render intervals 0, 1, and 3, including idle ticks between action steps, differing context/config timesteps, action process/apply ordering, exact render flags, overlay counts, and policy/physics counters.
- Added real-scene empty/multiple-sensor coverage for independent sampling periods and clock resets through both scene reset and sensor-only reset. Extended real-environment idle checks to preserve observation history and skip cost evaluation as well as observations, rewards, and terminations. Updated reset orchestration fakes to implement the explicit scene contract.
- Registered newly owned scenes and the modified real-environment test with `CleanupStack` immediately after construction. Fixture-owned contexts remain fixture-owned.
- `uv run pytest tests/test_sensor_timing.py tests/test_interactive_scene.py tests/test_manager_based_env.py tests/test_reset_relaxation.py tests/test_scene_registries.py --tb=short`: **157 passed** in 10.36 seconds.
- Repository-wide `uv run ruff check` and `uv run ruff format`: passed; one test file reformatted, 483 files unchanged. Targeted Pyright on both production modules, all three changed test modules, and `conftest.py`: **0 errors, 0 warnings**. `git diff --check`: passed.
- Final project-wide `uv run pyright`: **0 errors, 0 warnings**.
- Final full `uv run pytest`: **1983 passed, 1 skipped, 1 warning** in 97.65 seconds. The skip applies only to pygame Controller devices; the warning is the existing Gymnasium deprecation for `agxcave/Rock-Capturing-Easy-v0`. No test failures.
- Updated `docs/architecture.md` and the branch change fragment.

## Decisions

- Keep the six fixes in separate implementation commits, in the order above. Task 1 also includes the companion `Make AGX test resource cleanup exception-safe` commit (`167dfcdb`). Tests, necessary documentation, release notes, and plan progress belong with each fix.
- Native cleanup errors propagate without additional failed-state guards. Keep `_sim` and the singleton until cleanup succeeds; do not release them unconditionally in a `finally` block. The raised error is sufficient for the intended caller contract.
- Recommend both a commit title and body based on the actual changes being committed. The body should explain the problem, resulting behavior, and relevant verification.
- Preserve explicit manager construction/reset order and the existing always-present manager design. Do not introduce a generic manager registry or replace dependencies with dynamic attribute discovery.
- User decision (2026-11-23): remove the redundant environment `episode_length_buf`; `step_count` is the sole episode counter. Its last production readers migrated in April 2026. Preserve the Safe-RL wrapper’s independent vector buffer.
- Implementation choice for task 3: advance both policy counters after physics completes and before post-step manager evaluation, giving terms a consistent completed-step count. This timing change was introduced during implementation, separately from the user’s explicit buffer-removal decision. Its compatibility and exception-path implications are documented in task 3.
- Keep the current reset contract: curriculum first consumes completed-episode state; scene reset, events, and relaxation establish settled state; sensors invalidate caches; manager bookkeeping captures baselines before event state clears; episode counters reset; observation reset fills history once; reward and cost evaluate at `dt=0`. Zero dt still executes terms.
- Keep logging snapshots separate from environment state without migrating task curricula to a new episode-state API. Metric key/units and reporting frequency remain compatible.
- Leave `_last_obs` consolidation, a larger reset-phase extraction, seeding API changes, timestep-property changes, and asset behavior changes outside this sequence. They are not required to complete the six fixes.
- Follow `decision-log.md` and configuration ownership rules. No new config fields or edits to the decision log are needed.

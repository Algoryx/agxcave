# ManagerBasedEnv Refactoring - Part 3

## Goal

Finish the reporting changes around teleoperation termination: return consistent
metadata from idle steps, acknowledge teleoperation in episode summaries, and
remove the collector's redundant termination workaround.

This follows `_plan/manager-based-env-refactoring-part-2.md` and the implemented
fix that makes idle steps honor teleoperation termination requests. Keep that
fix. Action-step extras already combined task and teleoperation termination
before it; making extras task-only is not part of this work.

**Status:** All three steps implemented and verified.

## Implementation Steps

### 1. Return extras from idle steps

**Status:** Complete.

Implemented shared flag/counter reporting without manager metric collection on
idle calls. Action-step metric collection and log precedence remain unchanged.
Updated lifecycle documentation and the branch's change fragment.

Verification: manager environment and collector tests passed (65 tests); sensor
timing tests passed (41 tests) after updating their idle metadata assertion.
Regression coverage includes both teleoperation flags, idle calls before and
after action steps with decimation 4, optional costs, no action-manager
evaluation or metric collection, sensor/overlay updates, final metadata seen by
curriculum at reset, retained logs, and nested metadata isolation. Existing
observation-history and action log-precedence tests also pass. `uv run ruff check`,
`uv run ruff format`, `uv run pyright`, and `git diff --check` passed.

- Make `info["extras"]` available on every successful `step()` return, including
  nonterminal idle calls and idle teleoperation termination. `reset()` already
  returns extras.
- Update the environment's reporting flags and counters before taking the idle
  metadata snapshot. `extras["terminated"]` and `extras["truncated"]` must match
  the returned flags. Report the current episode length, lifetime policy-step
  count, and physics-step count so reset-time consumers see the completed
  episode's state.
- Preserve idle execution behavior: advance one ordinary physics tick, update
  sensors and the keybinding overlay, return cached observations and zero reward,
  and leave policy-step counters unchanged. Do not compute observations, rewards,
  costs, commands, or task termination conditions to populate reporting.
- Keep action-path metric collection and the existing retained reset logs.
  Separate common flag/counter bookkeeping from manager metric collection if
  needed so the idle path does not present stale manager values as newly
  evaluated metrics. Preserve the action path's existing log merge precedence.
- Continue returning `deepcopy(info)` so nested extras and teleoperation data
  remain isolated from subsequent steps, resets, and caller mutations. Keep the
  existing observation-buffer semantics and optional cost-info behavior.

**Primary files:** `agxcave/agxenvs/manager_based_env.py`,
`tests/test_manager_based_env.py`, and relevant lifecycle documentation.

**Verification:** Extend the existing idle termination regression for both
teleoperation flag values. Check extras presence, matching returned/internal
flags, accurate counters, cached observations, zero reward, and one physics tick
with decimation greater than one. Exercise an idle termination after action
steps and verify curriculum computation at the following reset sees the final
metadata. Update metadata-isolation tests that currently assert idle calls omit
extras, preserving their mutation checks. Retain coverage that idle calls do not
advance observation history or evaluate action-step managers.

### 2. Acknowledge teleoperation in episode summaries

**Status:** Complete.

Extracted `log_episode_summary()` and guarded script execution with `main()` so
reporting can be tested without starting a viewer. The summary acknowledges
teleoperation through the existing info flag and retains action-step task
reporting. Idle summaries omit retained task metrics and outcomes. Updated
reset documentation and the branch change fragment.

Verification: all 125 focused tests passed, including 19 new summary cases
covering idle endings with retained success/failure outcomes, action-step human
endings, task success/failure, timeout, and simultaneous task/human endings.
The summary tests also check that reporting leaves input metadata unchanged.
`uv run ruff check`, `uv run ruff format`, `uv run pyright`, and
`git diff --check` passed.

- Update `scripts/teleoperation_agent.py` to use
  `info["teleop_terminate_episode"]`, when true, to explicitly report that the
  episode was ended by teleoperation.
- Use the existing flag as the cause. No new termination flag, metric namespace,
  or synthetic `Episode_Termination/teleop` entry is needed.
- Preserve task-condition reporting for action steps. If task conditions and
  teleoperation both request termination, acknowledge both sources.
- For an idle teleoperation ending, avoid presenting retained task metrics or a
  retained `termination_reason` as a newly detected task success or failure.
- Rely on the extras contract from step 1 for terminal reporting. A fallback for
  missing extras is unnecessary once every step supplies them.

**Primary files:** `scripts/teleoperation_agent.py` and focused tests for episode
summary reporting.

**Verification:** Cover idle teleoperation termination, action-step teleoperation
termination, task termination, timeout, and simultaneous task/teleoperation
termination. Check the emitted summary, including a human-only ending with a
retained task outcome from a previous episode. Test reporting with controlled
inputs without requiring an interactive viewer; extract a small formatting
helper only if needed to make the existing script testable.

### 3. Remove the redundant collector break

**Status:** Complete.

Removed the teleoperation-specific `break`; collection now ends through the
returned termination/truncation flags. Retained cause-specific logging, final
frame processing and filtering, and the idle observation refresh. Updated the
collection documentation and the branch change fragment.

Verification: all 157 focused environment, sensor timing, collector, and episode
summary tests passed. The collector suite includes 32 new cases covering human
collection without action overrides, teleoperation/task/timeout/simultaneous
endings, final frame annotations and rejection filtering, no extra step after
termination, and observation refresh based on action source. Test environments
return termination with teleoperation requests. No owned AGX resources are
constructed by the new fake-environment tests. `uv run ruff check`,
`uv run ruff format`, `uv run pyright`, and `git diff --check` passed.

- Remove the `break` guarded by `teleop_terminate_episode` at the end of
  `LeRobotCollector.collect_episode()`. The loop already receives the combined
  termination result from `env.step()` and exits through
  `while not (done or truncated)`.
- Keep the conditional "Episode terminated by teleoperation" log message.
- Preserve processing and recording of the final frame before loop exit,
  including action-acceptance annotations and filtering behavior.
- Keep the collector's manual observation refresh when
  `info["action_source"] == "none"`. Idle steps still return cached observations,
  so that separate workaround remains necessary.

**Primary files:** `agxcave/agxrl/lerobot/collectors.py` and
`tests/test_lerobot_collectors.py`.

**Verification:** Cover human collection ending through returned termination
flags with no action override, collection ending on task termination or timeout,
and preservation of the final frame and cause-specific log. Check that no extra
step is taken after termination and that observation refresh still follows
`action_source`. Test environments must implement the updated contract: a
teleoperation termination request also returns `terminated=True`.

## Verification

Before implementation checks, confirm `.venv` exists and AGX is sourced
(`AGX_DIR` is set). Follow repository setup instructions if needed.

Run focused checks after each step, then run:

```bash
uv run ruff check
uv run ruff format
uv run pyright
uv run pytest tests/test_manager_based_env.py tests/test_sensor_timing.py tests/test_lerobot_collectors.py
git diff --check
```

Include the new episode-summary tests in the final test run. Broaden testing if
changes or failures reveal concerns outside these paths. Register cleanup with
`CleanupStack` immediately after constructing each owned AGX resource; close an
environment through `env.close()` rather than closing its owned objects directly.

## Decisions

- Return extras on all idle calls, rather than only on terminal idle calls.
  This intentionally extends the previous idle metadata contract.
- Combined return flags and extras flags describe the final episode outcome.
  `TerminationManager.terminated` and `.time_outs` continue to describe configured
  task conditions. Task rewards keep using the manager's state.
- `TeleoperationManager` supplies the human termination cause through the
  existing info flag. Logging consumers interpret that flag; the environment
  does not invent manager-owned metric names or overwrite task outcomes with a
  synthetic teleoperation reason.
- Preserve metadata isolation, idle physics and observation behavior, manager
  lifecycle ordering, and task-metric ownership. No new configuration fields or
  general episode-state API are required.
- Keep the observation-refresh workaround in the collector; remove only its
  redundant teleoperation-specific loop exit.
- Keep this plan updated with implementation status and verification results.
  Update relevant documentation and the branch's change fragment during
  implementation; do not edit `decision-log.md` or `releaselog.md`.

# Joint command delay as a duration

## Goal

Configure the delayed implicit joint controller's delay in seconds of simulation
time. Commands must become eligible after their configured duration even when no
subsequent commands arrive, independently of command frequency and physics
timestep. Read simulation time directly in the delayed controller when needed.

Status: implemented and verified after manual changes (2026-11-30).

## Original behavior

- `DelayedImplicitJointControllerCfg.delay` was an integer documented as steps.
- The delayed controller advanced a fixed-length deque on `set_target()`, so the
  actual unit is target updates rather than simulation steps.
- `JointInterface.preCollide(_t)` discarded the callback time and called
  each controller's parameterless `compute()`.
- Mimic controllers call their source's `compute()` and forward target setters.
  The new timing contract must also work through these paths.
- Reset clears target history and restores the command-mode-specific target.
- Excavator configuration used delays 14, 11, and 8 with comments assuming 60 Hz.

## Implementation Steps

1. Change the delay config to a seconds-based float with default `0.0` and finite,
   nonnegative validation in `validate()`.
2. Keep the controller API free of time arguments. Obtain submission and
   computation timestamps inside the delayed controller using
   `simulation().getTimeStamp()` from `agxPythonModules.utils.environment`.
   Mimic controllers and `JointInterface` use the ordinary target/compute API.
3. Replace the target-count buffer with pending timestamped target snapshots and
   a retained effective target. Keep this behavior in the delayed controller.
   Apply the eligibility, same-time, and reset rules below.
4. Migrate repository configurations and test fixtures to seconds according to
   the compatibility policy below. Document the unit change and saved-config
   migration in a branch-specific `changes/` entry.
5. Update existing tests without removing tests, add duration-specific coverage,
   run the checks below, and record the results in this plan.

## Verification

- Parametrize position, velocity, and effort timing behavior.
- Verify a single command becomes effective after its delay with no later input.
- Verify identical durations at different physics timesteps and command rates,
  including a duration that is not an integer multiple of the timestep.
- Check just before, at, and after an activation boundary, zero delay, multiple
  eligible commands, and multiple commands submitted at the same time.
- Repeated computation at the same timestamp must produce the same output;
  mimic evaluation must preserve the source's delay and output behavior.
- Verify reset discards pending commands and restores the normal reset target,
  including a new episode whose simulation clock starts again at zero.
- Reject negative, NaN, and infinite configured durations before configuring AGX
  actuators. Preserve deadbands, velocity limits, and motor locking behavior.
- Add integration coverage for command submission and `preCollide` computation
  through `JointInterface`, using the current simulation clock for each.
- Run `uv run ruff check`, `uv run ruff format`, and targeted `uv run pytest`
  covering controllers, interface, actions, builder, motor locking/reset, and
  excavator reset. Run `uv run pyright` to assess introduced typing errors.
- If `.venv` is missing, follow repository setup instructions. If `AGX_DIR` is
  unset, tell the user to source the local AGX Dynamics environment before tests.

## Decisions

1. **Controller timing API.** Keep `set_target()` and `compute()` free of
   time arguments. The delayed controller queries `simulation().getTimeStamp()`
   when accepting a command and computing its output. Other controllers do not
   need clock access. Mimic controllers forward target setters and compute calls
   without timestamps, and `JointInterface` does not forward callback time.
   This supersedes the original explicit-timestamp decision at the user's
   request on 2026-11-30.
2. **Config name and units.** Retain `delay`, change its
   type to `float`, interpret it exclusively as simulation seconds, and reject
   nonfinite or negative values.
3. **Activation and ordering.** Activate at the first
   computation at or after submission time plus delay, without interpolation.
   Process eligible snapshots in submission order; the latest eligible one wins.
   Commands submitted at the same timestamp preserve submission order. Zero
   delay becomes effective on computation at the submission time or later.
   Include a small floating-point tolerance so equivalent boundary times such
   as `0.3` and `0.300000000001` do not defer activation by a physics step.
   A command is due when
   `due_time <= simulation_time + 1e-12`, an absolute tolerance of one picosecond
   without a relative tolerance that grows with total simulation runtime.
   Verify that rounding-sized differences activate and a meaningfully future
   deadline remains pending.
4. **Reset and clock ownership.** Reset immediately empties pending
   commands and preserves the existing base reset target: hold the current joint
   position for position control, zero for velocity or effort control. Neither
   controllers nor `JointInterface` track or enforce clock progression, detect
   rewinds, or compensate for them. Pending commands retain activation timestamps
   only; do not add last-seen timestamp tracking or backward-time validation.
   Commands submitted after reset use the current simulation timestamp,
   irrespective of when or how the environment resets its clock. For
   example, after discarding old commands and rewinding from 10.0 to 0.0, a new
   command submitted at 0.0 with delay 0.2 is due at 0.2. Clock reset sequencing
   belongs to the caller.
5. **Repository defaults and saved configs.** Migrate
   excavator values to `14 / 60`, `11 / 60`, and `8 / 60` seconds, preserving the
   documented 60 Hz interpretation. Zero delays become `0.0`. Document manual
   migration of old saved configs; do not guess units from numeric magnitude or
   silently interpret integers as step counts.

## Scope

Changes cover joint controller timing, interface integration, configuration
migration, tests, and a release note. No new assets, wall-clock timing,
interpolation, random delays, or decision-log edits are planned.

## Implementation results

- The delayed controller reads the current simulation clock in `set_target()`
  and `compute()`. Controller APIs, mimic forwarding, and `JointInterface` do not
  require time arguments.
- Replaced command-count history with pending `(activation_time, target_snapshot)`
  entries and a retained effective target. Due commands activate in submission
  order with the specified absolute `1e-12` tolerance. Reset clears the queue and
  restores the command-mode-specific target without tracking clock progression.
- Validated finite, nonnegative delay durations before actuator configuration;
  migrated excavator defaults and zero-delay fixtures to seconds.
- Controller configs use typed `class_type` declarations. The builder and mixed
  config tests cast to `JointControllerBaseCfg` when invoking the common
  constructor contract.
- Added the saved-config migration instructions and clock behavior to
  `changes/fix-joint-command-delay-unit.md`.
- Updated existing tests and added duration, timestep/rate independence, boundary,
  same-time ordering, snapshot retention, mimic, clock-rewind/reset, validation,
  and interface simulation-clock integration coverage.

### Verification after manual changes (2026-11-30)

- `uv run pytest tests/test_joint_controllers.py tests/test_joint_interface.py
  tests/test_controller_builder.py tests/test_motor_lock_reset.py
  tests/test_native_motor_locking.py tests/test_joint_actions.py
  tests/test_boom_tip_actions.py tests/test_task_space_actions.py
  tests/test_excavator_reset.py`: **456 passed** in 35.02 seconds.
- `uv run ruff check` and `uv run ruff format`: passed.
- `uv run pyright` outside the sandbox: **0 errors, 0 warnings**.
- Test names describe duration-based activation, caller-controlled clock rewind,
  and delayed commands following the simulation clock through the interface.
- The native motor reset regression checks that discarded pending commands stay
  inactive after their former activation time.
- Integration tests use the actual environment simulation clock; standalone
  controller tests use an isolated native `agxSDK.Simulation` clock.

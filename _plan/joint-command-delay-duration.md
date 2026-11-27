# Joint command delay as a duration

## Goal

Configure the delayed implicit joint controller's delay in seconds of simulation
time. Commands must become eligible after their configured duration even when no
subsequent commands arrive, independently of command frequency and physics
timestep. Pass simulation time explicitly into the controller API.

Status: ready for implementation.

## Current behavior

- `DelayedImplicitJointControllerCfg.delay` is an integer documented as steps.
- The delayed controller advances a fixed-length deque on `set_target()`, so the
  actual unit is target updates rather than simulation steps.
- `JointInterface.preCollide(_t)` currently discards the callback time and calls
  each controller's parameterless `compute()`.
- Mimic controllers call their source's `compute()` and forward target setters.
  The new timing contract must also work through these paths.
- Reset clears target history and restores the command-mode-specific target.
- Excavator configuration uses delays 14, 11, and 8 with comments assuming 60 Hz.

## Implementation Steps

1. Change the delay config to a seconds-based float with default `0.0` and finite,
   nonnegative validation in `validate()`.
2. Implement the explicit timing API in the controller base, concrete
   controllers, mimic forwarding, and `JointInterface`. Audit all production and
   test call sites. Obtain timestamps at the simulation integration boundary;
   controllers must not read a global simulation clock.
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
- Add integration coverage for command timestamps and `preCollide` time passing
  through `JointInterface` to controllers.
- Run `uv run ruff check`, `uv run ruff format`, and targeted `uv run pytest`
  covering controllers, interface, actions, builder, motor locking/reset, and
  excavator reset. Run `uv run pyright` to assess introduced typing errors.
- If `.venv` is missing, follow repository setup instructions. If `AGX_DIR` is
  unset, tell the user to source the local AGX Dynamics environment before tests.

## Decisions

1. **Controller timing API.** Require
   `simulation_time: float` arguments on both `set_target()` and `compute()` for
   all joint controllers. A submission uses its actual simulation timestamp;
   computation uses the current physics callback timestamp. Non-delayed
   controllers accept but do not need the time; mimic controllers forward it.
   `JointInterface` reads simulation time when accepting commands and passes
   callback time when computing. Existing high-level action APIs can remain
   unchanged.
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
   Commands submitted after reset use the simulation timestamps supplied by the
   caller, irrespective of when or how the environment resets its clock. For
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
migration, tests, and a release note. No new assets, global clock access in
controllers, wall-clock timing, interpolation, random delays, or decision-log
edits are planned.

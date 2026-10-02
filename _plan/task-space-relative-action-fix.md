# Relative task-space action timing fix

## Goal

Branch: `fix/relative-task-action`.

Make relative position and pose commands apply once per policy action and hold
their resolved base-frame target through all inner physics steps.

## Implementation Steps

- Each position/pose subclass resolves its target in its own process_actions()
  override after calling the common scaling implementation.
  Declare a generic, non-optional pose/twist target on TaskSpaceAction. Each
  concrete action owns its apply_actions() implementation without an additional
  base class. Velocity actions skip pose resolution. Copy the measured
  orientation to own it.
- Apply IK to the resolved target with a fresh joint seed on each physics step.
- Initialize and reset pose targets to the current pose and twist targets to
  zero. Application always runs IK against a defined target; no missing-command
  state is needed.
- Both position command modes hold orientation from action arrival.
  Preserve velocity command interpretation, and reset velocity targets to zero.
  Document the behavior corrections without adding a timing-mode option.

## Verification

- Test position/pose actions with decimation 1/4/10, changed measured poses,
  scaling, rotation composition, repeated commands, zero deltas, rejection,
  reset, and idle holding. Retain absolute and velocity regressions.
- Run focused task-space, action manager, teleoperation, and conversion tests
  with the sourced AGX environment; run Ruff check/format and scoped typing.

## Decisions

- Six-dimensional rotations remain axis * angle in radians, in the base frame,
  with q_delta * q_current composition.
- Relative position actions hold the orientation measured at action arrival.
- Absolute position actions also hold orientation from action arrival.
- Velocity actions resolve a twist per command and initialize/reset it to zero.
- Scope includes the timing fix, target lifecycle refactor, position orientation
  holding, tests, and documentation. Tray integration follows separately.

## Status

TaskSpaceAction declares a generic pose/twist target and an abstract
`initial_target` property. Concrete actions and the pose converter implement
that property with their specific return type. The base class assigns
`self._target = self.initial_target` on initialization and reset, without casts
or command-type lookup tables. Pose targets use current FK; twists start at zero.

Each action processes and applies its own target. Position modes both hold
orientation from processing; linear velocity retains zero angular velocity.
No optional target state, extra inheritance layer, or pose getter is needed.

Final review: all eight modified files reviewed with no blocking correctness
findings. All 98 selected task-space action, action-space converter, and
teleoperation tests passed (40.65 s). Ruff check, format check, and git diff
--check passed. Checks used `uv run --no-sync`; the full test suite was not run.
Type checking remains unverified due to the unavailable Node.js dependency.

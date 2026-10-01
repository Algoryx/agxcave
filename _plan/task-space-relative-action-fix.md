# Relative task-space action timing fix

## Goal

Branch: `fix/relative-task-action`.

Make relative position and pose commands apply once per policy action and hold
their resolved base-frame target through all inner physics steps.

## Implementation Steps

- Cache the scaled pose target during process_actions(), copying AGX vectors
  and quaternions. Resolve each new action against the latest measured pose.
- Apply IK to the cached target with a fresh joint seed on each physics step.
- Reset clears the cache. Before a new command arrives, hold current joints.
- Keep absolute position/pose and velocity action behavior unchanged. Document
  the global behavior correction without adding a timing-mode option.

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
- This branch contains only the global timing fix, tests, and documentation;
  tray integration follows separately.

## Status

Implemented on refreshed origin/main (AGXCave 0.1.23). The 62 focused
task-space/action-bound/teleoperation/conversion checks pass; Ruff and scoped
Pyright pass. A broader run was interrupted in the unrelated Pygame joystick
startup subprocess test; focused checks use SDL dummy drivers.

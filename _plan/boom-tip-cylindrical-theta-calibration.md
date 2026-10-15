# Boom-tip Radial Control

## Goal

Keep boom-tip radial motion aligned with the tip after slewing, without assuming
that a slew joint coordinate equals geometric azimuth.

## Implementation Steps

1. Completed: replace velocity reference calibration with radial direction from
   current FK, projected perpendicular to the selected attachment's z-axis.
2. Completed: build velocity targets in apply_actions on every physics step.
3. Completed: derive position-target radial direction from FK at the requested
   slew coordinate, preserving absolute and relative position commands.
4. Completed: remove stored reference basis, lazy calibration, angle unwinding,
   and redundant velocity initialization. Clear velocity commands on reset.
5. Completed: adapt existing tests and add real-forwarder FK/Jacobian regression
   coverage across slew angles.
6. Completed: correct shared cylindrical frame conversion by composing the
   attachment matrix with its owning body's world matrix and the inverse base
   matrix. Support world attachments without a body.
7. Completed: add reference-transform tests for both body attachments, world
   attachments, and body motion; add forwarder axis alignment and position
   convergence regressions.
8. Completed: read one reference matrix per boom-tip action call, resolve theta
   through an explicit initialization hook before creating the first target,
   and remove obsolete boom-tip test mocks.
9. Completed: skip orientation calculations in hybrid position IK when only
   linear components are requested; retain the angular and full-pose paths.
10. Completed: share base-frame pose-error calculation between differential
    and hybrid position IK, including the translation-only shortcut. Extend
    linear/angular regression coverage to both methods.

## Verification

- After extracting the shared pose-error helper, focused position/pose tests
  passed: 66 passed, 31 deselected across IK methods and task-space actions.
- After cleanup, the complete task-space action, forwarder task-space, and IK
  test files produced 105 passed and 1 failed. The existing
  `test_forwarder_visualizes_rear_frame_observer` fails because `Forwarder895`
  does not define `rear_frame_observer`; the cleanup does not change that class.
- New regression tests verify one-time target initialization with a non-first
  theta joint and that hybrid IK skips orientation work only in linear mode.
- Focused velocity, boom-tip, and cylindrical action/configuration tests passed:
  35 passed, 40 deselected. This includes reference transforms, real-forwarder
  FK axis alignment, and boom-tip position convergence.
- Ruff check, format, and git diff --check passed.
- Headless physics simulation with corrected reference geometry: a 0.25 m/s
  radial command produced 0.240 m/s near reset and 0.247 m/s after approximately
  73 degrees of slewing. Pure slewing averaged -0.0016 m/s radial drift.

## Decisions

- The attachment defines only the cylindrical origin and vertical axis.
- FK supplies radial directions, accounting for slew sign and azimuth offsets.
- Keep Cartesian conversion in the action classes and preserve the hybrid IK
  solve; translation-only hybrid position IK skips unused orientation work.
- Pure vertical and slew velocity commands do not require a radial direction.
- Attachment frames are body-relative. Read current matrices on each conversion
  and use AGX row-vector composition: attachment-local * body-world * world-base.
- Fix reference geometry before considering changes to the hybrid IK solver.
- The task-space action initialization hook runs after joint resolution and
  before initial-target construction; reset does not rerun structural setup.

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
   and redundant velocity initialization. Process each new command before
   applying it, including after reset; no velocity-specific reset is needed.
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
11. Completed: remove the unused standalone cylindrical action and config.
    Move attachment lookup and reference transforms into BoomTipActionBase;
    remove coordinate conversion helpers and redundant transform wrappers.
    Adapt all existing cylindrical tests to cover boom-tip targets and geometry.
12. Completed: move boom-tip unit tests into tests/test_boom_tip_actions.py,
    including their affine velocity regression cases; share the Panda action
    environment fixture through tests/conftest.py.
13. Completed: use the real forwarder crane asset for velocity-action tests and
    retain the position-controlled Panda for position tests. Shared fixture
    setup builds only the articulation scene needed by each unit test.
    Rename the pure-slew test to describe commanded targets, and verify actual
    forwarder controller modes and velocity targets.
14. Completed: remove the configurable origin attachment index. Select the
    attachment internally. Keep geometry
    coverage for rotated/translated owning bodies, world attachments, and
    different slew coordinates.
15. Completed: remove the separate origin-joint field. Resolve both the direct
    theta command and cylindrical reference from swing_joint_name, validating
    it once against the controlled chain.

## Verification

- After consolidating the reference joint into swing_joint_name, focused
  boom-tip and forwarder regressions passed: 25 passed, 3 deselected. Tests
  verify that initialization uses that same joint's constraint for the frame.
- With the user's index-0 implementation, the attachment-independent reference
  regressions passed: 5 passed, 23 deselected.
- After removing the attachment-index option, focused boom-tip and forwarder
  tests passed: 25 passed, 3 deselected. No references to the removed config
  field remain in package code, scripts, or tests.
- After switching velocity fixtures to the forwarder, focused velocity and
  boom-tip tests passed: 29 passed, 36 deselected. The pure-slew regression also
  checks velocity controller modes and targets through the real joint interface.
- After splitting test files, all 65 action tests passed: 17 boom-tip tests and
  48 general task-space tests. The total collected case count is unchanged.
- After removing the generic cylindrical action, focused boom-tip, cylindrical
  configuration, and velocity tests passed: 37 passed, 40 deselected. Searches
  found no remaining references to the removed classes or conversion helpers.
- After extracting the shared pose-error helper, focused position/pose tests
  passed: 66 passed, 31 deselected across IK methods and task-space actions.
- After cleanup, the complete task-space action, forwarder task-space, and IK
  test files produced 105 passed and 1 failed. The existing
  observer test expected a nonexistent `rear_frame_observer`. Subsequently
  updated it to verify that the crane chain uses the actual RearFrame body and
  world transform; the focused regression passed (1 passed, 11 deselected).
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
- Tests follow the environment lifecycle: reset, process a new command, then
  apply it. Reset need not clear command buffers that will be overwritten.
- Keep cylindrical command types for boom-tip teleoperation. The unused generic
  cylindrical action was unreleased, so no deprecation compatibility is needed.
- Both hinge attachments describe the same cylindrical origin and normal.
  Reference tests preserve that relationship by moving both bodies together,
  and verify the transform without assuming which attachment is selected.

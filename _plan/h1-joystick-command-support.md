# H1 joystick command support

## Goal

Allow `agxcave play sb3 ... --command-device joystick` to steer a locomotion policy's velocity command without overriding the policy's joint actions.

## Implementation Steps

1. Add joystick-command configuration types describing a command-term dimension, its thumbstick or trigger input, deadzone, sign, and permitted command range.
2. Add an SB3 play wrapper that reuses AGXCave's existing joystick reader. Each policy step maps the current stick/trigger deflection directly to the command-term override.
3. Use the existing H1 command configuration to define direct left-stick forward/yaw commands, L2/R2 lateral commands, and a face-button command reset.
4. Add joystick orbit-camera input through the generic viewer: the right stick rotates the active orbit view and the D-pad zooms it, while retaining AGX mouse controls. Read the live camera pose relative to the moving target and update on AGX frames.
5. Reuse existing joystick reserved-button conventions for viewer lifecycle controls: Options/Menu closes the application and Create/View starts a new episode; add Square/X to pause and Triangle/Y to step once while paused.
6. Extend the play CLI to select either the existing keyboard wrapper or the new joystick wrapper, print the appropriate bindings, and accurately report completed episodes after early exit.
7. Add focused unit coverage for CLI selection and joystick-command integration using a mocked joystick; manually verify H1 play with the physical controller.

## Verification

- Run focused unit tests after approval.
- Run `ruff check` and `ruff format`.
- Manually run H1 play with `--command-device joystick`, verify direct stick/trigger control, reset button, and retained policy locomotion.

## Decisions

- Joysticks use direct velocity control: each stick or trigger's current deflection determines the corresponding command, and releasing it returns that dimension to zero.
- Left stick Y sets forward/backward and left stick X sets left/right yaw. L2/LT and R2/RT set lateral commands.
- Right stick rotates the existing AGX orbit camera. D-pad up/down zooms it in/out. The viewer owns orbit-camera updates so the controller feature does not duplicate camera mathematics or interfere with mouse operation.
- The viewer uses AGX's native `setOrbitCamera` API to create the initial node-tracking manipulator. Each joystick update derives the eye and up vectors from the live camera pose and applies them with `applyCameraData` so the mouse manipulator remains in place. While camera input is active, the up vector eases toward an upright pose over time instead of snapping there on the first input frame. AGX reports the camera eye in world coordinates and the orbit center relative to the tracked marker; add the marker's world position before computing the offset. H1 uses an inverted horizontal right-stick axis and an orbit rate of `3.0` rad/s.
- An `ExampleApplicationListener` samples camera input on AGX frames, including paused frames, at up to 60 Hz. Camera motion uses elapsed wall time rather than the policy step interval.
- AGX retains registered listeners for the application's lifetime. The joystick play wrapper closes its camera listener before closing the environment; the listener then ignores callbacks and releases its viewer and joystick references.
- D-pad input is normalized in the joystick layer: SDL-recognized controllers expose it as buttons, while raw fallback devices expose it as a hat.
- This is separate from `TeleoperationManager`: that manager overrides policy actions, while this feature owns only a command-term override.
- Cross/A resets command targets to zero. Square/X pauses/continues, Triangle/Y advances one paused step, Create/View starts a new episode, and Options/Menu closes the application.
- H1 provides AGXCave's standard fallback input-index map for controllers SDL does not recognize; a device-specific map can replace it if a controller reports a different layout.

## Verification Notes

- Focused viewer and wrapper tests pass (21 tests), as do Ruff checks.
- Manual H1 play exposed incorrect zoom and low camera update frequency after the first mouse-camera fix. The coordinate conversion and frame-based sampling have since been revised and need another physical controller check. Direct stick/trigger control also awaits manual verification.
- Added a mouse-roll handoff test for joystick yaw, pitch, and zoom. The joystick uses elapsed frame time to ease mouse-created roll toward upright only while camera input is active. Physical camera feel still needs checking.
- Added a regression test that fails when two joystick updates replace the mouse manipulator. It passes after switching updates to `applyCameraData`; all 25 focused viewer and wrapper tests pass. Physical mouse drag and joystick continuity still need checking.
- A probe with the installed AGX binding showed that a registered listener and its Python payload survive dropped Python references and garbage collection; clearing the payload releases it. Added a wrapper close regression test for callback shutdown and viewer/joystick collection.

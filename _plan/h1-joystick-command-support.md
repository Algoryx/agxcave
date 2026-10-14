# H1 joystick command support

## Goal

Allow `agxcave play sb3 ... --command-device joystick` to steer a locomotion policy's velocity command without overriding the policy's joint actions.

## Implementation Steps

1. Add joystick-command configuration types describing a command-term dimension, its thumbstick axis, deadzone, sign, rate of change, and permitted command range.
2. Add a stateful SB3 play wrapper that reuses AGXCave's existing joystick reader. Each policy step integrates the selected stick axes into a persistent velocity target, clamps it to the trained range, and sets the command-term override.
3. Use the existing H1 command configuration to define left-stick forward/lateral and shoulder-button yaw rate controls plus a face-button command reset.
4. Add joystick orbit-camera input through the generic viewer: the right stick rotates the active orbit view and the D-pad zooms it, while retaining AGX mouse controls.
5. Reuse existing joystick reserved-button conventions for viewer lifecycle controls: Options/Menu closes the application and Create/View starts a new episode; add Square/X to pause and Triangle/Y to step once while paused.
6. Extend the play CLI to select either the existing keyboard wrapper or the new joystick wrapper, print the appropriate bindings, and accurately report completed episodes after early exit.
7. Add focused unit coverage for CLI selection and joystick-command integration using a mocked joystick; manually verify H1 play with the physical controller.

## Verification

- Run focused unit tests after approval.
- Run `ruff check` and `ruff format`.
- Manually run H1 play with `--command-device joystick`, verify the HUD, latching behavior, clamping, reset button, and retained policy locomotion.

## Decisions

- Joysticks use rate control rather than direct velocity control: releasing a stick preserves the current velocity target.
- Left stick Y adjusts forward/backward command and left stick X adjusts lateral command. L1/LB and R1/RB adjust left/right yaw commands.
- Right stick rotates the existing AGX orbit camera. D-pad up/down zooms it in/out. The viewer owns orbit-camera updates so the controller feature does not duplicate camera mathematics or interfere with mouse operation.
- The viewer uses AGX's native `setOrbitCamera` update API. Its heading is measured from negative Y toward positive X, so the stored initial heading is derived with `atan2(offset_x, -offset_y)`; this prevents the first controller input from moving the camera to a different orbit pose. H1 uses an inverted vertical right-stick axis and an orbit rate of `3.0` rad/s.
- D-pad input is normalized in the joystick layer: SDL-recognized controllers expose it as buttons, while raw fallback devices expose it as a hat.
- This is separate from `TeleoperationManager`: that manager overrides policy actions, while this feature owns only a command-term override.
- Cross/A resets command targets to zero. Square/X pauses/continues, Triangle/Y advances one paused step, Create/View starts a new episode, and Options/Menu closes the application.
- H1 provides AGXCave's standard fallback input-index map for controllers SDL does not recognize; a device-specific map can replace it if a controller reports a different layout.

## Verification Notes

- Focused wrapper tests and Ruff checks pass.
- Manual H1 play with a physical controller verified latching velocity commands, lifecycle buttons, D-pad zoom, native orbit-camera control, and retained mouse camera operation.

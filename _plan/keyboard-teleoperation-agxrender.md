# Keyboard teleoperation with agxRender

## Goal

Keep built-in task teleoperation and H1 policy command keys usable alongside agxRender shortcuts.

## Implementation Steps

1. Compare the task defaults on main with the installed agxRender build and the WARA keyboard changes from !337.
2. Remap conflicting task defaults and document the shared-key overlaps. Update the H1 command mappings and user-facing key hints.
3. Check the new defaults for duplicates and reserved keys. Preserve action directions, bounds, increments, modes and joystick settings.

## Verification

- Run the teleoperation, SB3 wrapper, and CLI tests on AGX 2.42.3.2, then run the full suite.
- On buildagent10, source the selected AGX setup in Bash and use the checkout's Python 3.12 environment. For AGX master, select TurboVNC display `:1` and the session Xauthority described in the handoff. For AGX 2.42.3.2 use the VirtualGL route.
- Start WARA with `python scripts/teleoperation_agent.py --task agxcave/Wara-Lift-Part-Easy-Task-Space-v0 --device keyboard --show-transitions`. Focus the viewer, press A, and verify both directions for translation, tilt, tool-axis rotation and grip. Hold Up and Down separately and release each key. Repeat with debug rendering enabled and with Shift or right mouse held. Confirm action values and inspect the glyph scale. Release a key while the viewer has lost focus and check for stale motion on returning.
- Repeat with representative joint-space, excavator, forwarder, Franka and GoFa configurations. Check A, Q, T and any slow-mode toggle. Confirm that function keys freed by the remaps still work in the viewer and produce no task action. In H1 SB3 keyboard playback, check forward, lateral, yaw, command zero, episode restart, pause and single-step.
- For each approved layout, compare the in-window legend with the effective bindings. Check task docs and the H1 command help strings for any key names written in text.
- Verify agxRender using a detached renderer checkout and load the proposed config files into that runtime for the smoke test.

## Decisions

- Base the MR on main, which already includes the WARA hold mappings. Use the renderer branch for validation with the installed AGX master build.
- Keep Up/Down for WARA tilt, forwarder speed and H1 forward velocity. These existing bindings run before the viewer's glyph-scaling fallback. Use other keys for the newly remapped actions.
- For WARA joint-space, keep the adjacent 1/2 through 7/8 and O/P pairs. Use U/I and J/K for joints 5 and 6. WARA supplies a single simulation with an empty native scene list. Accept the Alt-digit and Shift-O/P overlaps to preserve the plain-key layout.
- For WARA task-space, preserve the IJKL movement cluster, O/U height, arrows, Page Up/Page Down, and 0 for slow mode. Use adjacent V/B for the gripper. Track viewer modifier forwarding for L, O and 0 as a native AGX follow-up.
- For Excavator, use the number-row equivalents of F1 through F10 and keep Left/Right for bucket rotation. This preserves the authors' grouping and accepts the same Alt-digit overlap as WARA.
- For Forwarder joint-space, retain the driving arrows and crane pairs 1/2 through 7/8. Put grapple grip on U/I and rotation on J/K to keep both pairs together.
- For Forwarder boom-tip, keep the existing 1/2, 3/4 and 5/6 direction pairs. Match the joint-space grapple grip and rotation keys and their directions with U/I and J/K.
- For the Forwarder Cartesian config, preserve the 1/2, 3/4 and 5/6 axis pairs and use U/I and J/K for the grapple, as in the registered Forwarder tasks.
- For Franka joint-space, match WARA for joints 1 through 6, use adjacent V/B for the seventh joint, and keep O/P for grip.
- For GoFa joint-space, use the same six pairs and O/P grip as WARA joint-space, with U/I and J/K replacing F1 through F4.
- For GoFa task-space position, keep all the original bindings. The numeric X/Y/Z pairs match Forwarder Cartesian, and O/P matches the six-joint GoFa layout.
- For GoFa task-space pose, match the position layout for translation and grip. Use U/I, J/K, and V/B for rotation with the right-hand key increasing the command. Keep 0 for slow mode.
- For H1 keyboard playback, keep A/D for lateral velocity. Right-mouse flight claims those keys in agxRender. Use X to zero commands and keep the driving arrows and N episode restart.
- Keep the shared A/Q/T controls. Right-mouse flight claims A/Q, and the Shift+Q pacing/quit overlap belongs to the native AGX input-routing follow-up.

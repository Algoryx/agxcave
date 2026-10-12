# Schunk EGU 60 stable-grip environment and scripted experiments

## Goal

Provide a managed RL task for retaining a rigid cube with minimal grip force during
prescribed gripper motion, and scripted experiments using the same reset, actions,
observations, and physics as RL. No automated tests or training runs are requested.

## Implementation Steps

1. Reuse the existing EGU 60 WARA finger traits, with two collision boxes per
   finger and their existing visual meshes. Record source and task geometry hashes.
2. Add a standalone coupled-finger asset, kinematic housing, and calibrated
   measurement frames. Reuse the shared assembly and existing joint controllers.
3. Register `agxcave/Stable-Grip-Schunk-EGU60-v0` using `ManagerBasedEnv` directly.
   A reset event prepares the grasp using action-manager commands and simulation
   stepping, then ordinary reset relaxation produces the episode's initial state.
4. Add analytic stationary/vertical/lateral/combined motion with a smooth ramp,
   physics-rate wrench/slip diagnostics, manager observations/rewards/terminations,
   and a basic SB3 PPO configuration.
5. Add optional solver settings owned by SimulationContext, contact presets, and
   scripts for single runs, parameter sweeps, force ramps, plotting, and summaries.
6. Document commands, measurement conventions, numerical defaults, and limitations.

## Verification

Run Ruff check and format; exercise short scripted static and motion experiments,
reset repeatability, timestep changes, and solver presets. Inspect geometry alignment,
force/slip signs, mass, calculated targets, sampling rates, effective solver settings,
and preparation/episode separation. Do not add tests or run pytest.

## Decisions

- Standard ManagerBasedEnv and reset events; no environment subclass.
- EGU 60 WARA fingers with two collision boxes per finger, coupled
  velocity action, dynamic fingers, kinematic housing, ideal sensing.
- 500 Hz physics, 100 Hz control; positive action closes, speed limit 0.01 m/s,
  driving actuator limit +/-100 N.
- 40 mm cube, density 1000 kg/m^3 (mass 0.064 kg), friction 1.0, restitution 0,
  nominal hard-PLA contact Young's modulus 3.5e9 Pa.
- Per-finger static hold prediction N=mg/(2 mu); five sweep targets
  N_k=1.1 N * 1.5^k for k=0..4. For g=9.81 they are
  0.345312, 0.517968, 0.776952, 1.165428, 1.748142 N.
- Preparation target 10 N/finger, speed limit 0.001 m/s, 0.25 s settling and
  airborne stability windows; explicit timeouts and saved failure traces.
- Motion ramp 2 s; f=0.5..2 Hz, acceleration=1..4 m/s^2, displacement limit
  0.15 m and velocity limit 0.5 m/s; enforce combined ramped limits.
- Episodes 10 s including startup. Drop displacement 0.04 m; excessive contact
  force 50 N/finger. Recovery: slip below 0.001 m/s and bilateral contact for 0.1 s.
- Separate additive retention/displacement/slip/normal-force/excess/drop rewards;
  no action-switching penalty or immediate termination for small slips.
- Record physics-rate diagnostics and complete policy-rate observations/actions
  under outputs/stable_grip. Preserve trajectories across numerical configurations.
- Direct cone preset explicitly enables exact cone projection. Record contact
  solve mode separately from global iterative forcing.
- Defer sensor effects, hardware integration, domain randomization, and training.

## Progress

Implemented the registered managed task, reset event, coupled gripper asset,
41-value ideal observations, rewards/terminations, solver overrides, SB3 config,
experiment recording, sweeps, summaries, and plots.
The task now reuses the existing WARA finger geometry. Generated hull assets,
export metadata, the offline exporter, and the geometry preview were removed
at the user's request.

Implementation refinements:
- The loaded assembly closes along world y; motion is in world x/z. Finger frames
  use outward normal x, vertical tangent y, and the corresponding lateral tangent z.
- Initial joints open to 0.035 m to avoid spawning the 40 mm cube inside the WARA
  fingers. The WARA lower joint limit is 0.011 m. Cube/support centers are at world
  z=0.636504/0.611504 m, aligned with the WARA tip region. Finger measurement frames
  lie on the inward tip-box faces; the housing grasp frame is at z=-0.186504 m.
- Preparation gain is 1e-6 m/(s N), with fast approach until bilateral contact;
  the scripted feedback gain is 1e-5 m/(s N), preserving the hard contact material.
- Scripted force transition ramps for 1 s, then requires 0.1 s near target before
  motion. Transition and acquisition forces are excluded from measured force means
  and peaks, and retained separately. Transition timeout is 15 s.
- Physics traces use end-of-step timestamps; disabled contact points are excluded.
- Motion limits use analytic ramp extrema and conservative one-axis velocity bounds;
  the quadrature combined-motion bound is exact and does not miss between-step peaks.
- Measurement aperture is the separation between the inward tip-box planes.
- Scripted phases are seeded by default; --phase fixes a controlled phase.

Historical scripted verification used the previous finger geometry, with artifacts
in /tmp (no generated outputs added to the repo). These results do not verify the
WARA geometry change:
- All five force targets retained the cube in short direct static runs.
- Vertical, lateral, and combined 3 s motions retained the cube at 1.748142 N.
- Direct and split solving completed for both box and cone; 40-iteration iterative
  contact solving timed out below the preparation force with the same controller.
  Failures are saved as preparation failures, not hidden by altered parameters.
- 0.001 and 0.005 s timesteps retained 100 Hz control and completed short runs.
- Repeated resets restored counters/action history and the same seeded trajectory;
  measured preparation forces stay within a settling range, not bit-identical.
- Confirmed cube mass, target calculation, observation shape, wrench signs,
  exact direct cone setting, and CSV/trace/plot generation.
- Zero-velocity hold and smooth force-ramp runs completed; reusable caller configs
  keep their original episode duration when passed to the experiment runner.
- Ruff check/format and targeted Pyright passed (0 errors/warnings); no tests were
  added and pytest was not run.

Remaining research calibration includes actuator/controller gains across solver
settings, force acquisition transients, and the shared source assembly's micron-scale
connector snapping discrepancies. Hardware calibration and RL training remain deferred.

WARA change verification: run Ruff check/format and inspect references. No new
automated tests or simulation runs are requested for this change.

Visual debugging subsequently reproduced the user's blank normal view in offscreen
captures. Shaders were enabled and visual nodes existed, but the entire normal
scene was invisible. Disabling shaders displayed the WARA meshes and cube; the
stable-grip scene now explicitly sets `enable_shaders=False`. This was checked
with viewer captures, without automated tests or grasp experiment runs.

The standalone assembly is rotated 180 degrees about world x to point the fingers
down. Its origin moves to z=0.823008 m, preserving cube/support heights and the
tip contact region. Finger frame tangents are reversed locally to keep measured
vertical slip positive world-up. Grasp axes now align with world (+x, +y, +z).
The viewer is centered at z=0.74 m to include the housing and cube.

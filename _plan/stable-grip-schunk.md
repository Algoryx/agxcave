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
- Preparation target 2 N/finger, approach/correction speed limits 0.005/0.001 m/s,
  gain 1e-3 m/(s N), 0.01 s stability windows, and temporary actuator cap 2.2 times
  the per-finger target; explicit timeouts and saved failure traces.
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
- Initial joints open to 0.03095 m to avoid spawning the 40 mm cube inside the WARA
  fingers. The WARA lower joint limit is 0.011 m. Cube/support centers are at world
  z=0.636504/0.611504 m, aligned with the WARA tip region. Finger measurement frames
  lie on the inward tip-box faces; the housing grasp frame is at z=-0.186504 m.
- Preparation gain is 1e-3 m/(s N), with fast approach before contact;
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

## Reset speed tuning

Goal: reduce reset toward less than 0.1 seconds of wall time, clarified by the
user during tuning. Preserve the user's 2 N target; tune the stability windows.

Implementation steps:
1. Recompute preparation commands every physics step through the action manager.
2. Separate free-space approach speed from the force-correction speed cap; switch
   to force control on first contact. Reduce the initial opening while leaving
   clearance around the default 40 mm cube.
3. Render preparation at the configured render interval and record physics steps,
   simulated duration, and preparation control frequency.
4. Tune gains/speeds with actual reset runs, inspect peak forces and repeated reset
   success, and update defaults/documentation with the measurements.

Verification: the user explicitly requested tuning runs. Use temporary artifacts
under /tmp, without adding automated tests or running pytest. Check Ruff afterward.

Decisions: policy/experiment control remains at 100 Hz; preparation runs at 500 Hz
with the default physics timestep. Preserve the user's staged preparation edits
(2 N target, 0.1 s stability windows) as the tuning baseline. The tuned windows
are 0.01 s; complete reset timing includes ordinary scene relaxation.

Baseline: the current 100 Hz controller with 5 mm/s speed and gain 1e-4 timed out
after 15 simulated seconds (10.37 wall seconds); peak forces were about 50.6 N
and final contacts were lost. Faster reset requires controlled contact acquisition,
as well as a shorter approach.

Implemented physics-rate preparation, separate approach/correction caps, a
prediction of the remaining tip-plane gap, latched contact acquisition, and
rendering at the configured interval. Reuse the sensor's end-of-step cache rather
than recomputing contacts for each preparation command. The cube/support are
centered at y=-0.0007353 m, and the temporary support permits frictionless centering.
The gripper's initial joints are rebound at their prepared opening, avoiding the
passive finger's initial coupled-drive correction. A temporary 4.4 N actuator cap
bounds acquisition; current-position hold is captured and the original 100 N cap
is restored before ordinary scene relaxation/policy control.

Tuning compared gains, speed caps, clearances, and actuator caps. Higher correction
speeds were less repeatable. The selected gain is 1e-3, correction cap 1 mm/s,
approach cap 5 mm/s, and geometric initial opening 0.03095 m. Main-joint position
readings are relative to this rebound pose; policy aperture remains geometric.

Ten repeated resets succeeded with the final 10 ms windows: about 0.06–0.07 s
headless with diagnostics for subsequent resets, with the first around 0.12 s.
Peak acquisition force was about 2.25 N/finger; completed reset forces were about
1.8 N/finger. A one-second static run reached the first force-sweep target and
retained the cube, with measured mean force about 0.351 N/finger. Application/model
initialization is excluded from reset timings. The sub-0.1 s target is reached for
repeated headless resets, not guaranteed for the first reset or rendered runs.
Other numerical/physical settings need separate calibration.
Rendering preparation took about 0.23–0.24 s for repeated offscreen resets. The
single-run CLI now leaves preparation drawing off with `--render`; use
`--render-preparation` to explicitly inspect acquisition, with the same physics.

Final verification also reset after one-second combined-motion zero-velocity
episodes: the cube remained held, subsequent resets took about 0.076/0.086 s
while another experiment process was running, and the actuator range was restored
to (-100, 100) N. The final one-second static runner completed and retained the
cube at the lowest sweep target. Ruff check/format and whitespace checks passed.
No automated tests were added or run.

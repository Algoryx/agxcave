# Schunk EGU 60 stable grip

`agxcave/Stable-Grip-Schunk-EGU60-v0` holds a dynamic cube between coupled Schunk
EGU 60 fingers while a kinematic housing follows a prescribed trajectory. Scripted
agents and RL use the same `ManagerBasedEnv`, reset event, action manager,
observations, materials, and physics loop. There is no environment subclass.

The gripper reuses the existing `WaraFinger1Body` and `WaraFinger2Body` traits
from `schunk_EGU_60/fingers.openplx`: two collision boxes per finger, with their
existing WARA visual meshes. These are EGU 60 fingers. The standalone task uses
the shared assembly and drive train, with no wrist camera or camera mount.
Initial geometric jaw positions are 0.03095 m, with the WARA minimum of 0.011 m.
The joints are rebound at this pose to avoid a coupled-drive startup correction;
reported main-joint positions therefore use this pose as their zero reference.
The nominal initial tip-plane gap exceeds the default cube width by about 47 µm.
The cube is centered between the asymmetric tip planes at world y=-0.0007353 m.
The cube
center starts at world z=0.636504 m, aligned with the fingertip region; the
invisible support center is at z=0.611504 m.
The assembly starts at z=0.823008 m with a 180-degree rotation about world x,
so the fingers point down from the housing toward the cube.

The scene disables shader rendering. In the current AGX viewer setup, enabling
the shader state produces a blank normal view even though the visual meshes load
and collision debug rendering works. Offscreen captures confirmed that disabling
shaders displays the WARA gripper and cube.

The default perspective camera looks straight along world +y from
`(0, -0.75, 0.74)`, with world z up and a 45-degree field of view. It stays fixed
so both lateral x and vertical z motion are visible. A stationary, vertical grid
panel sits behind the gripper at world y=0.15 m, using AGX's `textures/grid.png`.
The panel has collisions disabled and does not participate in reset relaxation.
Camera placement is configured by `scene.viewer`; grid placement, size, and
texture repetition are configured by `scene.backdrop`. Perspective means the
background grid is a movement reference, rather than a calibrated ruler at the
gripper's depth.

## Starting parameters

| Parameter | Default |
| --- | --- |
| Cube side / density / derived mass | 0.04 m / 1000 kg/m³ / 0.064 kg |
| Finger–cube friction / restitution | 1.0 / 0 |
| Contact Young's modulus | 3.5e9 Pa, nominal hard PLA |
| Physics / policy frequency | 500 Hz / 100 Hz |
| Driving actuator force range | -100 to +100 N |
| Maximum commanded jaw velocity | 0.01 m/s |
| Preparation force | 2 N per finger |
| Preparation approach / correction speed limits | 0.005 / 0.001 m/s |
| Preparation force gain | 1e-3 m/(s N) |
| Preparation stability windows | 0.01 s each |
| Preparation actuator cap | min(actuator limit, 2.2 × target), default 4.4 N |
| Scripted speed limit | 0.001 m/s |
| Episode / motion ramp duration | 10 s / 2 s |
| Drop displacement / excessive force | 0.04 m / 50 N per finger |

Young's modulus is a contact-model parameter, not a deformable-body model. Its
initial value is consistent with a [NatureWorks PLA datasheet](https://www.natureworksllc.com/~/media/technical_resources/technical_data_sheets/technicaldatasheet_2003d_ffp-fsw_pdf.pdf).
The water-density mass and contact stiffness are independently configured.

For symmetric static retention, the predicted normal force **on each finger** is
`N_hold = mass * abs(gravity_z) / (2 * friction)`. The default sweep uses
`1.1 * N_hold * 1.5**k`, for `k = 0..4`:

| Target | Per-finger normal force (N) |
| --- | ---: |
| 1 | 0.345312 |
| 2 | 0.517968 |
| 3 | 0.776952 |
| 4 | 1.165428 |
| 5 | 1.748142 |

Targets are recomputed from configuration. This ideal static prediction is shared
across numerical configurations; actual force, slip, and retention are measured.
The actuator's effort limit is distinct from either finger's measured contact force.

## Commands

Run commands from the repository root, with AGX sourced:

```bash
source /opt/Algoryx/AGX-2.42.3.0/setup_env.bash

# Lowest computed static force target; add --render for the viewer.
uv run python -m scripts.stable_grip.run --motion static

# Inspect closing and support removal as well (drawing increases reset wall time).
uv run python -m scripts.stable_grip.run --motion static --render-preparation

# A prescribed motion with a fixed force target, in N per finger.
uv run python -m scripts.stable_grip.run --motion combined --frequency 1 --acceleration 2 --force-target 1.748142

# Reach the selected target, then hold zero commanded jaw velocity during motion.
uv run python -m scripts.stable_grip.run --motion vertical --force-target 1.748142 --controller zero

# Smooth force ramp during a stationary hold.
uv run python -m scripts.stable_grip.run --force-target 0.345312 --force-ramp-end 1.748142

# Five-target static comparison, using three seeds.
uv run python -m scripts.stable_grip.sweep --motions static --models box --solves direct

# Numerical settings and motion sweeps. Inspect the case count before running.
uv run python -m scripts.stable_grip.sweep --timesteps 0.001,0.002,0.005 --dry-run
uv run python -m scripts.stable_grip.sweep --timesteps 0.001,0.002,0.005 --limit 10

# Figures for a run or an entire sweep; optionally export every trace.
uv run python -m scripts.stable_grip.plot outputs/stable_grip/<run-or-sweep> --all-traces

```

Run directories are unique by default. An explicit `--output` must name a new
directory. Scripts never overwrite an existing experiment. Results stay under
`outputs/stable_grip` and are not intended for committing.

Single runs accept `--model box|cone`, `--solve direct|iterative|split`,
`--iterations`, and `--force-iterative`. Sweeps accept comma-separated `--models`,
`--solves`, `--iteration-counts`, `--timesteps`, `--motions`, `--frequencies`,
`--accelerations`, `--seeds`, and optionally `--force-targets`.
Direct contact solving uses the engine's default iteration counts in a sweep;
the single-run `--iterations` option can explicitly override them.

Control always runs at 100 Hz. A timestep must be an integer subdivision of
0.01 s; decimation changes accordingly. Iteration overrides configure resting,
impact, and dry-friction iterations. Global iterative forcing is recorded
separately from the contact solve type. The direct cone preset explicitly enables
exact cone projection. Named box/cone settings identify formulations, without
asserting a measured fidelity ranking.

Use `--density`, `--cube-size`, `--friction`, and `--youngs-modulus` to override
the physical starting values. Large cubes may also require a wider initial jaw
position in the environment configuration. Material values, controller settings,
and effective solver settings are saved with each run.

## Reset and experiment phases

Ordinary reset restores assets and manager state. A reset event enables an
invisible cube-only support, samples the motion, and closes around the cube.
Once both measured forces are near the preparation target, it commands zero jaw
velocity, waits for settling, disables support contact, and checks airborne
stability. Normal scene relaxation completes reset. Grasp preparation has bounded
phase timeouts, is excluded from episode rewards/counters, and is recorded when
diagnostics are enabled.

The preparation controller updates every physics step (500 Hz by default) through
the existing action manager. Free-space approach uses up to 5 mm/s. It brakes
before the next step could close the nominal tip-plane gap, then uses force gain
`1e-3 m/(s N)` with a separate 1 mm/s correction cap. First contact latches force
control, preventing a brief contact loss from triggering another fast approach.
The temporary support has zero friction to permit centering; finger–cube friction
remains 1.0. The preparation actuator cap bounds acquisition forces, and the
original actuator range is restored before returning control to the policy.
Zero-speed hold captures the current jaw position; a nonzero velocity command
releases it. Hard contact can produce acquisition transients, which remain visible
in the preparation trace.

`GraspPreparationCfg` owns `target_force`, `approach_speed`, `closing_speed`,
`force_gain`, `actuator_force_limit_factor`, `settling_seconds`, `airborne_seconds`,
`stable_speed`, and `phase_timeout`. `settling_seconds` is used for target-force
acquisition (both fingers within 10%, plus a 1 µN numerical tolerance) and supported
settling. The three continuous stability windows default to 10 ms each. Phase
timeouts remain 15 s. Rendering during preparation follows `sim.render_interval`.
The preparation log records phase durations, physics steps, simulation/wall time,
control frequency, and the temporary actuator cap.
`--render` draws the experiment and force transition after reset. Preparation runs
without drawing by default; `--render-preparation` enables preparation drawing and
also opens the viewer. Offscreen viewer checks took about 0.23–0.24 s for repeated
resets with preparation drawing, versus about 0.06–0.07 s without drawing.
The source assembly also reports micron-scale connector snapping discrepancies
from its existing rounded mounting transforms; these are retained for inspection.

Scripted runs next ramp from the prepared force to the selected target over one
second. The housing stays stationary until mean force is within
`max(2 * deadband, 5% * target)` with bilateral contact for 0.1 s. This phase has a
15 s timeout. Drops during the transition count as retention failures; preparation
failures are reported separately. The default scripted force gain is
`1e-5 m/(s N)`, deadband 0.01 N. Both are configurable.

The measured motion/hold lasts the requested `--duration`, including its motion
startup. The runner ends at this measurement horizon; the task's configured time
limit also bounds the whole transition and measurement sequence. Ordinary RL
starts its motion with the first policy action following reset, without a scripted
force transition.

## Motion

Vertical motion uses world z; lateral motion uses world x. Both lie in the contact
plane; the closing axis is world y. Combined motion uses a quarter-cycle phase
offset between its two sinusoids. Housing rotation is fixed.

Sample frequency `f` and acceleration amplitude `a_max`; set
`A = a_max / (2*pi*f)**2`. A quintic position envelope smoothly ramps the sinusoid
from rest. Its position, velocity, and acceleration are analytic, including the
envelope derivatives. At each physics step, average velocity over that interval
reproduces the analytic position at step boundaries without teleporting the housing.
Acceleration during startup includes the envelope contribution.

Sampled RL ranges are 0.5–2 Hz and 1–4 m/s². Trajectories must satisfy combined
displacement and speed limits of 0.15 m and 0.5 m/s, including startup. Fixed sweep
combinations that exceed these limits are reported as invalid configurations.
Seeds and phases are reused across numerical configurations.
Scripted phase is sampled from the seed by default; `--phase 0` fixes it explicitly.

## Measurement conventions

Each finger frame lies at the center of the inward face of its WARA tip box:
local `(-0.010800, -0.002210, -0.063504)` m for finger 1 and
`(-0.010531, -0.000011, -0.063504)` m for finger 2, relative to its body.
Frame x is the outward contact normal; frame y is world-up; frame z is the lateral
tangent completing a right-handed frame. Consequently, lateral slip has opposite
coordinate signs on the two fingers.

- Wrench: cube force **on the finger**, followed by torque about the frame origin;
  `[Fx, Fy, Fz, Tx, Ty, Tz]` in N and N m. Compressive normal force gives positive Fx.
- Normal force: sum of enabled contact-point normal-force magnitudes, in N.
- Slip: cube point velocity minus finger point velocity at the measurement origin,
  projected onto frame y/z, in m/s. Angular velocity contributes to point velocity.
- Angular slip: cube angular velocity minus finger angular velocity, in the finger
  frame, in rad/s. These are ideal kinematic measurements; no optical sensor model
  or contact-validity masking is applied to policy slip values.
- Aperture: separation between the inward tip-box planes along the closing axis,
  in m. Contact positions are recorded separately.
- Actual finger velocities: velocity relative to the housing, positive closing,
  in m/s. Previous executed action is the bounded closing velocity, also in m/s.
- Motion lookahead: world acceleration vectors in m/s² at offsets
  `[0, 0.05, 0.1, 0.2, 0.4]` s, using the actual ramped motion reference.
- Relative displacement: cube center in the housing's grasp frame minus its prepared
  reference, in m. With the supplied housing orientation, grasp axes are world
  `(+x, +y, +z)`; the displacement plots use these grasp coordinates.

The 41-value policy vector concatenates: both planar slips (4), both angular slips
(6), both wrenches (12), aperture (1), finger velocities (2), previous executed
velocity (1), and motion lookahead (15). Cube pose, contact validity, enabled contact
points, penetration, and force directions are diagnostics.

Reward terms separately cover retention, relative displacement, slip, normal force,
excessive force, and drops. Manager reward weights are rate weights multiplied by
the control period. Drops and excessive force receive strong terminal penalties;
subthreshold recoverable slips do not terminate. Peak force/displacement are tracked
at physics rate so events between policy updates remain detectable.

## Recorded files and comparison

- `env.yaml`: resolved managed configuration, including the scripted timeout guard.
- `metadata.json`: physical/software values, WARA finger traits and geometry hashes, controller,
  actual trajectory, preparation phases, effective solver configuration, and target.
- `preparation.jsonl`, `transition.jsonl`, `physics.jsonl`: separate physics-rate
  traces. Each row contains contact diagnostics, executed velocity, actuator effort,
  and acceleration lookahead. Physics timestamps denote the end of each step.
- `policy.npz`: observations and times have length N+1; actions, executed velocities,
  force targets, and rewards have length N. Action i produces observation i+1.
- `summary.json`: status, preparation success, retention, measured mean/peak force,
  transition peak force, accumulated/signed slip, penetration, displacement, recovery,
  and throughput. The measured force statistics exclude the force transition.
- Sweeps also write `cases.json` and `results.csv`. Plotting adds `traces.png`,
  `retention_force.csv`, and `retention_force.png`.

Recovery requires slip below 1 mm/s with bilateral contact for 0.1 s. Unrecovered
events remain explicit. Sweep summaries report preparation success, retention given
preparation, and overall success, grouping repeated seeds for the same settings.
Compare measured force at matched empirical retention rates and inspect uncertainty
with enough repetitions; the initial scripts do not estimate a hardware discrepancy
score or establish real-world transfer performance.

The earlier broad numerical sweeps used the previous finger geometry. Reset speed
tuning and a short static experiment have since exercised the WARA model with the
default direct box contact solver. Repeated headless resets complete in about
0.06–0.07 s with diagnostics, with the first reset around 0.12 s on the development
machine; timings exclude application/model initialization. All ten repeated resets
succeeded, peak preparation force was about 2.25 N per finger, and a one-second
static experiment retained the cube at the first sweep target. Rendering adds
overhead. These timings are measurements, not a guaranteed bound. Other solver
settings, cube dimensions, and material values still need calibration.

## RL configuration

The task exposes standard environment/SB3 entry points for existing train/play
commands. `StableGripEnvCfg` owns preparation, episode, and termination parameters;
`StableGripGripperCfg` owns housing motion and actuator limits. Configure reward
weights and motion sampling through the same configuration used by scripts.

The PPO configuration is an initial CPU baseline. No policy training, hardware
calibration, sensor noise/delay, domain randomization, or automated tests are part
of this implementation.

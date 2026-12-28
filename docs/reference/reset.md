# Reset

This document describes how episode reset is implemented in AGX Cave, what AGX
state it changes, and how the call is propagated from the Gymnasium environment
down to terrain, assets, sensors, and reset events.

## When Reset Is Used

The main reset entry point is `ManagerBasedEnv.reset()` in
[`agxcave/agxenvs/manager_based_env.py`](https://github.com/Algoryx/agxcave/blob/main/agxcave/agxenvs/manager_based_env.py).
It is the Gymnasium reset hook and is normally called:

- before the first episode starts;
- after `step()` returns `terminated=True` or `truncated=True`;
- by training, evaluation, teleoperation, and debug scripts before collecting a
  fresh rollout.

`ManagerBasedEnv.step()` does not reset the environment by itself. It only
reports termination and timeout flags. The caller, or an RL wrapper, is
responsible for calling `env.reset()` to start the next episode.

There are also lower-level reset methods that can be called directly in debug
scripts, such as `scene.reset()`, `terrain.reset()`, or `asset.reset()`. Those
perform only their local part of the reset and do not run the full manager stack.

## High-Level Order

When `cfg.seed` is set, `ManagerBasedEnv` seeds the global Python, PyTorch, and
NumPy generators before building the scene and managers.

`ManagerBasedEnv.reset(seed=...)` performs these operations in order:

1. An explicit `seed` reseeds both the Gymnasium generator and the global
   generators. When the first reset omits `seed`, Gymnasium uses `cfg.seed` and
   the global streams continue. Later resets without a seed continue the
   existing streams. The reset then clears `extras["log"]`.
2. Computes curriculum using completed-episode state and statistics. Curriculum
   updates any generation inputs before the scene resets; BucketFilling synchronizes
   terrain recipe difficulty here.
3. Calls `self.scene.reset()` to reset terrain, assets, asset controllers, and sensors.
4. Calls `EventManager.apply("reset")` to establish randomized episode state.
5. Calls `self.scene.post_reset_relaxation()` to settle the reset state, then
   invalidates sensor caches so initial consumers sample the settled state.
6. Resets managers in order: `ActionManager`,
   `RewardManager`, `CostManager`, `CurriculumManager`, `CommandManager`,
   `EventManager`, then `TerminationManager`. Stateful reward/cost terms capture
   the settled scene before event-term bookkeeping resets. `EventManager.reset()`
   collects/clears metrics and resets stateful event terms without executing events.
7. Resets teleoperation devices, if configured, and updates the scene decorator.
8. Clears episode counters while preserving lifetime counters. Events and manager
   reset callbacks can still read the completed episode's counters.
9. Resets `ObservationManager`, initializing history with one sample, and
   evaluates reward/cost terms at `dt=0.0`,
   then returns `(obs, info)`. These computations see episode step zero;
   zero dt does not suppress term execution.

There is one event mode, `reset`. Its functions run after `scene.reset()` so
asset default resets do not overwrite randomized physical state. Preparation
that affects terrain generation belongs in the curriculum or the resetting
object, rather than a physical reset event.

## Call Flow

```mermaid
flowchart TD
    A[External caller or RL wrapper] --> B[Seed and initialize log]
    B --> C[Compute curriculum and generation inputs]
    C --> D[InteractiveScene.reset: terrain, assets, sensors]
    D --> E[EventManager.apply reset: physical randomization]
    E --> F[InteractiveScene.post_reset_relaxation]
    F --> S[Invalidate sensor caches]
    S --> G[Reset action, reward, cost managers]
    G --> H[Reset curriculum and command managers]
    H --> I[EventManager.reset: metrics and stateful event terms]
    I --> J[Reset termination and teleoperation]
    J --> K[Clear episode counters]
    K --> O[Reset observations and initialize history once]
    O --> L[Evaluate dt=0 reward/cost]
    L --> M[Return obs and info]
```

## What Reset Does Through AGX

There is no single AGX "reset simulation" call in the normal episode reset path.
The simulation object is kept alive. Reset is implemented by mutating selected
AGX objects back to cached or sampled state.

### Terrain

`TerrainModel.reset()` in
[`agxcave/agxenvs/terrains/terrain_model.py`](https://github.com/Algoryx/agxcave/blob/main/agxcave/agxenvs/terrains/terrain_model.py)
does the terrain-specific work:

- Gets the soil simulation interface with `terrain.getSoilSimulationInterface()`.
- Clears terrain particles with
  `getGranularBodySystem().clearAllParticles()`.
- Either regenerates the heightfield with `build_heightfield()` when
  `regenerate_each_episode=True`, or restores `_initial_heights`.
- Writes heights through `terrain.getResizedHeightField(...)` and
  `terrain.setHeights(..., resetCompaction=True)`.
- Updates the terrain renderer with `renderer.last(sim.getTimeStamp())`.
- Calls `terrain.triggerForceAvalancheAll()`.

This means reset clears dynamic soil particles and restores or regenerates the
terrain surface, but it does not rebuild the whole AGX simulation and does not
step the simulation.

### Rigid Bodies

Single rigid-body assets such as `BoxRigidBody`, `SphereRigidBody`, and mesh
rigid bodies inherit from
[`RigidBody`](https://github.com/Algoryx/agxcave/blob/main/agxcave/agxenvs/assets/rigid_body.py). On reset they:

- restore their cached spawn transform with `RigidBody.setTransform(...)`;
- restore configured linear velocity with `setVelocity(...)`;
- restore configured angular velocity with `setAngularVelocity(...)`.

The spawn transform is created from the asset config `init_state` when the asset
is initialized.

### Articulations

OpenPLX-backed articulated assets, such as the excavator, forwarder, and Franka,
load their OpenPLX model once during asset initialization and cache body and
assembly transforms after applying their initial config.

Their reset implementations use helpers from
[`agxcave/agxenvs/assets/articulation.py`](https://github.com/Algoryx/agxcave/blob/main/agxcave/agxenvs/assets/articulation.py):

- `reset_bodies(...)` calls `setLocalTransform(...)`,
  `setVelocity(agx.Vec3())`, and `setAngularVelocity(agx.Vec3())` for each
  cached `agx.RigidBody`.
- `reset_hinge_angle_history(...)` clears hinge rotational history with
  `setWindingNumber(0)` and `setLastAngle(0)`, then calls
  `getAttachmentPair().transform()` to refresh the angle from the restored pose.
  This helper preserves constraint reference configurations, lock targets, and
  motor lock settings; it does not set joint targets to zero.
- The asset restores the whole assembly pose with
  `_assembly.setPosition(...)` and `_assembly.setRotation(...)`.
- Vehicle assets keep relaxation mechanics out of `reset()`. The excavator and
  forwarder lock actuators in `prepare_reset_relaxation()` and unlock them in
  `finalize_reset_relaxation()`.
- `Articulation.reset()` then calls `joint_interface.reset()` to reset controller
  targets and actuator holding references. Controller commands are sent through
  the OpenPLX signal interface on the next joint-interface update.

### Joint Interfaces And Controllers

`Articulation.reset()` calls `joint_interface.reset()` after restoring the bodies
and assembly pose. The interface resets controllers in construction order, with
source controllers before their mimics. The scene calls each asset's `reset()`;
it does not separately reset joint interfaces.

The base controller resets its target according to command mode: current joint
position for position control, zero velocity for velocity control, or zero
effort for effort control. The ideal PD controller restores the current joint
position with zero velocity and effort. The delayed implicit controller also
samples a new delay, clears its target history, and seeds the history with the
reset target.

For motor actuators, the implicit controller first disables zero-speed locking
through `actuator_locked_at_zero_speed = False`, then restores
the setting imported with the motor when `cfg.locked_at_zero_speed` is `None`,
or the explicit `True` or `False` override. Mimic controllers perform the same
disable step and restore their source controller's setting. Disabling first is
necessary to release the previous holding reference: assigning `True` to an
already enabled zero-speed lock retains its old held position after a body
teleport. This refresh belongs to the actuator controller, which can drive a
motor separate from the joint's main constraint.

### Sensors

Sensors are reset after assets. `HeightScanner.reset()` clears cached terrain
heights when its config uses `update_terrain_heights_every="reset"`. The next
observation then rebuilds the interpolation data from the current AGX terrain
heightfield.

Mounted cameras restore their original pose relative to the parent body and
match its motion on reset. After reset events, `scene.post_reset_relaxation()`
calls `sync_to_mount()` on each sensor before any physics step, even when
relaxation is disabled. This keeps a teleported parent and its camera aligned
without forcing the lock joint to correct their separation. World-mounted
cameras return to their original pose with zero velocity.

After relaxation, the environment calls `reset_after_relaxation(steps)` on each
sensor. This invalidates readings taken during reset setup and restarts the
sampling clock so manager baselines and initial observations use the settled scene.

### Event Reset Terms

`EventManager` only supports `EventTermCfg(mode="reset")`. On every full
environment reset it calls each configured event function as:

```python
term_cfg.func(env, **term_cfg.params)
```

Common reset events in [`agxcave/agxenvs/mdp/events.py`](https://github.com/Algoryx/agxcave/blob/main/agxcave/agxenvs/mdp/events.py)
include:

- `reset_asset_state_uniform`: samples root position and orientation, then calls
  `asset.set_root_pose(...)` and `asset.set_root_velocity(...)`.
- `reset_joints_from_range`: samples joint positions, calls
  `asset.set_joint_positions(...)`.
- `reset_joints_to_ground_pose`: uses terrain scan data and inverse kinematics
  to set excavator joints.
- `randomize_terrain_bulk_properties`: writes sampled terrain material
  parameters to the AGX terrain material.
- `randomize_contact_material_parameters`: updates a scene contact material.
- `sample_reach_target_pos`: updates an existing configured scene frame's
  position through `frame_cfg`, preserving its orientation. Declare the frame
  with `FrameCfg` first; see [scene frames and migration](scene_frames.md).

`EventManager` runs reset terms in configured term order. Reset events must not
step the simulation; reset-time stepping is owned by
`InteractiveScene.post_reset_relaxation()`.

`Articulation.set_joint_positions(...)` uses AGX reconfiguration rather than
directly writing every joint angle. It builds an `agxModel.ConstraintPosition`
for each requested joint, places the assembly in an `agxSDK.Collection`, calls
`agxModel.ReconfigureRequest.computeTransforms(...)`, applies the result with
`applyTransforms(...)`, and optionally rebinds constraints.

`ReconfigureRequest` does not support wires and only partially supports tracks.
PowerLine components, including drivetrains and hydraulics, require explicit
handling to keep their internal state consistent with reconfigured body poses.
Assets using these subsystems must provide that handling; see the
[official AGX reconfiguration documentation](https://www.algoryx.se/documentation/complete/agx/tags/latest/doc/UserManual/source/agxmodel.html#reconfigure-request).

## Scene-Owned Reset Relaxation

Reset relaxation means stepping AGX immediately around reset so contacts,
constraints, motors, and terrain interactions can settle before the first policy
observation. AGX Cave uses a two-phase reset followed by one explicit relaxation
phase:

1. Restore phase: `scene.reset()` restores canonical state only. Terrain
   restores terrain-owned state. Each asset restores a fixed, known-good
   baseline snapshot. Asset controllers and sensors clear their reset-time
   state. No simulation stepping is allowed, and no event should overwrite the
   cached baseline snapshot.
2. Episode initialization phase: `EventManager.apply("reset")` applies per-episode
   changes such as random joints, random root poses, terrain randomization,
   material randomization, and target sampling. These changes are episodic and
   must not refresh asset reset baselines.
3. Relaxation phase: `scene.post_reset_relaxation()` owns all reset-time
   stepping. The scene asks assets to prepare for relaxation if needed, for
   example by locking motors at zero speed or clearing temporary forces. The
   scene steps the simulation, asks participating assets whether they are
   relaxed, and accepts the reset only after all required participants report a
   relaxed state for the configured number of consecutive steps. The scene then
   asks assets to finalize relaxation, for example by unlocking motors. The
   simulation timestamp is set to zero before relaxation and restored to zero
   before reset returns, so each episode starts from timestamp `0.0`.

By default relaxation steps headlessly, matching the config-driven, fast-reset
intent. Setting `ResetRelaxationCfg.render_relaxation=True` instead draws OSG
graphics for each relaxation step by delegating to
`SimulationContext.step(render=True)` — the same path `ManagerBasedEnv.step()`
uses for regular simulation steps — which is useful for visually debugging why
a scene fails to relax. This requires a graphics context: `SimulationCfg`
must not have both `headless=True` and `render_interval=0`, since that
combination starts AGX with no graphics context at all.
`ManagerBasedEnvCfg.validate()` rejects that combination up front when
`render_relaxation=True`. `InteractiveScene` reaches the simulation and graphics context
through a single `SimulationContext` (`sim_ctx`), so any caller constructing
`InteractiveScene` outside of `ManagerBasedEnv` must build one — either the
normal owning `SimulationContext(cfg, agx_args)`, or, for callers that
bootstrap AGX themselves (pytest fixtures, `init_app`-driven scripts),
`SimulationContext.create_from_agx_env(sim, app, root)` to wrap the existing objects
without taking over process ownership.

Terrain can also participate through `TerrainBaseCfg.relaxation`, which defaults
to disabled. Its explicit lifecycle hooks follow the same shared contract as
assets. `DeformableTerrain` always queues a full native avalanche evaluation on
reset. Its status uses the native last-step activity and pending-work APIs; the
scene only registers the configured terrain participant and runs the shared
convergence policy. The native readiness APIs are available in AGX 2.50.0.0.
See [terrain readiness](../guides/terrains.md#terrain-readiness-during-reset).

The asset hooks should separate mechanics from convergence:

- `prepare_reset_relaxation()` and `finalize_reset_relaxation()` are lifecycle
  hooks. They let an asset handle mechanics the scene should not know about,
  such as zero-speed motor locks.
- `reset_relaxation_status()` is the convergence hook. It lets an asset define
  when its own reset state has settled and report the metrics that are still
  failing.
- `AssetBase` defines the reset relaxation hook contract because `AssetBaseCfg`
  owns `RelaxationCfg`. Subclasses override the default methods when they support
  relaxation behavior.
- Fixed step counts are only safety budgets or compatibility fallbacks. They do
  not answer whether the scene is physically relaxed.
- An asset that enables relaxation must override `reset_relaxation_status()` or
  inherit a concrete asset implementation that provides it; otherwise the scene
  can step centrally but cannot know when that asset has settled.
- If relaxation is disabled for an asset that still defines prepare/finalize
  hooks, the scene logs a warning and skips the asset. This keeps
  `RelaxationCfg(enabled=False)` useful as a temporary off-switch.

A generic velocity-based relaxed configuration is a useful first criterion for
assets whose relevant AGX bodies can be named:

```python
from agxcave.agxenvs.utils.configclass import ConfigBase, configclass


@configclass
class ResetRelaxationCfg(ConfigBase):
    enabled: bool = True
    max_steps: int = 120
    stable_steps: int = 3
    fail_on_unstable: bool = True
    log_every_n_steps: int = 0
    render_relaxation: bool = False


@configclass
class RelaxedBodyCfg(ConfigBase):
    body: str
    max_linear_velocity: float = 0.05
    max_angular_velocity: float = 0.05


@configclass
class RelaxationCfg(ConfigBase):
    enabled: bool = True
    bodies: tuple[RelaxedBodyCfg, ...] = ()
    required: bool = True


DISABLED_RELAXATION_CFG = RelaxationCfg(enabled=False)


@configclass
class AssetBaseCfg(ConfigBase):
    relaxation: RelaxationCfg = DISABLED_RELAXATION_CFG
```

For an articulation, each `RelaxedBodyCfg.body` can name a body inside the
assembly. If `RelaxationCfg.bodies` is empty, the articulation evaluates its
`reference_body_name`. The asset evaluates the selected bodies with
`getVelocity()` and `getAngularVelocity()` and reports relaxed only when all
configured bodies are below their configured velocity thresholds. More
specialized assets can add custom criteria, but the scene remains the owner of
stepping and aggregation.

Rigid body collections check every body by default. To
select bodies or customize thresholds, use collection keys in
`RelaxationCfg.bodies`.

To tune `max_steps`, temporarily enable per-step diagnostics:

```python
reset_relaxation = ResetRelaxationCfg(
    max_steps=600,
    log_every_n_steps=1,
)
```

Each logged line includes the relaxation step, asset name, relaxed flag, reason,
scene-stable flag, and status metrics such as body linear and angular
velocities. When logging is enabled, the step where the scene reaches stability
is always logged even if it does not fall on the configured interval. Find the
first step where `scene_stable=True`, then set `max_steps` slightly above that
value and return `log_every_n_steps` to `0`. Using a larger interval, such as
`log_every_n_steps=10`, is useful for long relaxation budgets when exact
per-step tuning is not needed.

The intended environment reset order is therefore:

```python
# Curriculum computes first, preparing terrain generation inputs.
self.scene.reset()
self.event_manager.apply("reset")
self.scene.post_reset_relaxation()
# Invalidate sensor caches.
# Reset action, reward/cost, curriculum, and command managers.
self.event_manager.reset()  # collect metrics and reset stateful event terms
# Reset termination and teleoperation, then clear episode counters.
# Reset observations and initialize history once at episode step zero.
# Evaluate reward/cost at dt=0.
```

That ordering keeps baseline restoration deterministic, keeps episodic
randomization explicit, and makes all reset stepping visible in one scene-owned
method.

## How Assets Are Handled

Asset reset is polymorphic. `AssetBase` declares an abstract `reset()` method,
and `InteractiveScene.reset()` calls it on every scene asset. Each asset defines
which state it restores.

Current asset behavior:

- `RigidBody` assets restore their configured initial transform and velocities.
- `RigidBodyCollection` delegates reset to its child assets and restores the
  collection assembly pose.
- `Articulation` provides a reset that restores cached AGX body transforms,
  hinge rotational history, assembly pose, and controller state. Subclasses can
  extend this behavior.
- `LogPile` resamples generated log placements on reset. An explicit
  `rigid_bodies` mapping preserves insertion order and reapplies each entry's
  optional fixed pose relative to the pile's `position` and `yaw`. Entries without
  a pose are shuffled for placement and stacked independently of fixed logs.
  Individual logs only clear velocities. Piles restored from files or copied from
  logs keep their saved world poses on reset.

Articulation body transforms are cached only during asset initialization and
then used as the stable baseline for `reset()`. Reset events and asset resets
must not refresh asset reset baselines; doing so makes sampled episode state the
next reset baseline and can accumulate relaxation drift across episodes.

## What Reset Does Not Do

Normal episode reset does not:

- destroy and recreate `agxSDK.Simulation`;
- reload OpenPLX files;
- call `Simulation.cleanup(...)`;
- automatically reset when `step()` returns `terminated` or `truncated`;
- guarantee that every asset returns to `cfg.init_state`, because some assets
  use a no-op reset or custom reset behavior and rely on reset events to restore
  their state.

Full AGX teardown happens in `ManagerBasedEnv.close()`, where
`SimulationContext.close()` calls `sim.cleanup(agxSDK.Simulation.CLEANUP_ALL,
False)`.

## Curriculum and manager bookkeeping


`ManagerBasedEnv.reset()` computes curriculum using the completed episode's scene
state, counters, and manager statistics before resetting the scene. A curriculum
that changes generation inputs must update those inputs during `compute()`.
BucketFilling's difficulty curriculum synchronizes its terrain recipe this way.

Curricula run on every environment reset, including the first reset, rather than
on each policy step. At startup there is no completed episode: counters and reward
sums are zero, and episode metadata in `extras` may be absent. Terms must handle
this initial call safely. For example, H1 reports its starting velocity range and
only expands it after a qualifying completed episode. The reset replaces
`extras["log"]` before curriculum computation; curricula should read completed
reward sums from the reward manager and episode metadata from the environment.

`scene.reset()` resets terrain, assets, configured frame poses, and sensors, then
`event_manager.apply("reset")` establishes randomized physical state. Only the
`reset` event mode is supported; these events run after scene reset so default
asset resets do not overwrite their poses or joint states.

Once the scene has settled and sensor caches have been invalidated, managers reset
in the [order above](#high-level-order). Reward and cost terms capture their
baselines before event bookkeeping collects and clears metrics and resets stateful
event terms. Manager and teleoperation reset callbacks can still read the completed
episode's counters. The environment then clears `step_count` and preserves lifetime
counters. At episode step zero, observation reset initializes history with one
sample, followed by reward and cost evaluation at `dt=0.0`. That evaluation can
still update term state.

Curriculum computation precedes command reset, so updated ranges on the live
command term are used when commands are resampled for the next episode. Command
terms also sample during construction to make commands immediately available;
the first environment reset samples again. A manual command override is preserved
instead of resampling until the override is cleared.

`EventManager.reset()` does not execute events. Direct callers that previously used
it for randomization must call `apply("reset")` separately, after resetting the
scene. Event application retains metrics until the following bookkeeping reset.

# Reset

This document describes how episode reset is implemented in AGXCave, what AGX
state it changes, and how the call is propagated from the Gymnasium environment
down to terrain, assets, sensors, and reset events.

## When Reset Is Used

The main reset entry point is `ManagerBasedEnv.reset()` in
[`agxcave/agxenvs/manager_based_env.py`](../agxcave/agxenvs/manager_based_env.py).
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

`ManagerBasedEnv.reset(seed=...)` performs these operations in order:

1. Seeds PyTorch and NumPy if a seed is provided.
2. Calls `self.scene.reset()` to restore terrain, assets, asset controllers, and
   sensors to their baseline episode state. In the current implementation, this
   also performs hidden relaxation steps for some vehicle assets.
3. Clears `extras["log"]`.
4. Computes curriculum state before event reset terms run.
5. Resets managers in this order:
   `CommandManager`, `CurriculumManager`, `ActionManager`,
   `ObservationManager`, `RewardManager`, `CostManager`, `EventManager`,
   `TerminationManager`.
6. Resets teleoperation devices, if configured, and updates the scene decorator.
7. Computes the initial observation, reward, and cost at `dt=0.0`.
8. Resets episode counters and returns `(obs, info)`.

The important ordering detail is that `scene.reset()` restores the baseline
scene first, and `EventManager.reset()` runs later. Reset events are therefore
allowed to overwrite the restored asset state for the new episode, for example
by randomizing a stone pose or setting excavator joints to a sampled pose.

This ordering is only safe if `scene.reset()` is a restore-only operation. The
current code violates that separation in a few places by stepping the simulation
during `scene.reset()` or from a reset event. The intended reset structure is:
restore canonical state, apply per-episode event changes, then run relaxation
centrally from the scene before computing observations, rewards, costs, or
termination state.

## Call Flow

```mermaid
flowchart TD
    A[External caller or RL wrapper] --> B[ManagerBasedEnv.reset]
    B --> C[Seed NumPy and PyTorch if seed is given]
    B --> D[InteractiveScene.reset]

    D --> E[TerrainModel.reset]
    E --> E1[clearAllParticles]
    E --> E2[Rebuild or restore terrain heightfield]
    E --> E3[Update renderer timestamp and trigger avalanche]

    D --> F[For each scene asset]
    F --> G[asset.reset if implemented]
    G --> H{Asset type}
    H --> I[Articulation: reset bodies, constraints, assembly pose]
    H --> J[RigidBody: reset transform and velocities]
    H --> K[Collection or pile: delegate to child assets]
    I --> I1[Some vehicle assets step the simulation today]
    F --> L[joint_interface.reset if present]
    L --> M[controller.reset]

    D --> N[For each sensor]
    N --> O[sensor.reset if implemented]

    B --> P[Compute curriculum state]
    B --> Q[Reset managers]
    Q --> R[Command, action, reward, cost, termination state]
    Q --> S[EventManager.reset]
    S --> T[EventTermCfg mode=reset functions]
    T --> U[Asset pose, joint pose, material, terrain, target randomization]
    T --> U1[relax_system may step the simulation today]

    B --> V[Teleoperation reset]
    B --> W[Initial observation, reward, cost]
    W --> X[Return obs and info]
```

## What Reset Does Through AGX

There is no single AGX "reset simulation" call in the normal episode reset path.
The simulation object is kept alive. Reset is implemented by mutating selected
AGX objects back to cached or sampled state.

### Terrain

`TerrainModel.reset()` in
[`agxcave/agxenvs/terrains/terrain_model.py`](../agxcave/agxenvs/terrains/terrain_model.py)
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
[`RigidBody`](../agxcave/agxenvs/assets/rigid_body.py). On reset they:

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
[`agxcave/agxenvs/assets/articulation.py`](../agxcave/agxenvs/assets/articulation.py):

- `reset_bodies(...)` calls `setLocalTransform(...)`,
  `setVelocity(agx.Vec3())`, and `setAngularVelocity(agx.Vec3())` for each
  cached `agx.RigidBody`.
- `reset_constraints(...)` optionally calls `constraint.rebind()`, resets
  prismatic lock position with `getLock1D().setPosition(0.0)`, clears
  `getMotor1D().setLockedAtZeroSpeed(False)`, resets hinge winding with
  `agx.RotationalAngle.safeCast(...).setWindingNumber(0)`, and resets hinge
  lock position with `getLock1D().setPosition(0.0)`.
- The asset restores the whole assembly pose with
  `_assembly.setPosition(...)` and `_assembly.setRotation(...)`.
- Vehicle assets currently perform relaxation inside their own reset methods:
  `KomatsuExcavator.reset()` locks actuators, sends zero velocity targets, steps
  the simulation with `sim.stepForward()` 60 times, and unlocks the actuators;
  `Forwarder895.reset()` locks actuators, calls `sim.stepForward()` 5 times, and
  unlocks the actuators.
- Some assets also send zero targets through the OpenPLX signal queue using the
  joint interface and `Signals.send(...)`.

The excavator reset is a heavier reset than the Franka reset. The Franka
restores its cached body/constraint state and re-applies configured position and
zero velocity targets without a relaxation loop.

### Joint Interfaces And Controllers

After each asset reset, `InteractiveScene.reset()` checks whether the asset has
a `joint_interface`. If so, it calls `joint_interface.reset()`, which calls
`reset()` on each controller.

Most controllers currently have no internal reset work. The delayed implicit
controller is stateful: it samples a new delay, clears its target history, and
fills the history with the current target.

### Sensors

Sensors are reset after assets. `HeightScanner.reset()` clears cached terrain
heights when its config uses `update_terrain_heights_every="reset"`. The next
observation then rebuilds the interpolation data from the current AGX terrain
heightfield.

### Event Reset Terms

`EventManager` only supports `EventTermCfg(mode="reset")`. On every full
environment reset it calls each configured event function as:

```python
term_cfg.func(env, **term_cfg.params)
```

Common reset events in [`agxcave/agxenvs/mdp/events.py`](../agxcave/agxenvs/mdp/events.py)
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
- `sample_reach_target_pos`: updates an `agx.ObserverFrame` target with
  `setTransform(...)`, creating and adding it to the simulation if needed.
- `relax_system`: sets the simulation timestamp to zero, calls `stepTo(t)`, and
  sets the timestamp back to zero.

`EventManager` runs reset terms in configured term order. If `relax_system` is
configured as one of those terms, relaxation is hidden inside the event stack
instead of being owned by the scene, and any later reset event can still modify
state after the relaxation step.

`Articulation.set_joint_positions(...)` uses AGX reconfiguration rather than
directly writing every joint angle. It builds an `agxModel.ConstraintPosition`
for each requested joint, places the assembly in an `agxSDK.Collection`, calls
`agxModel.ReconfigureRequest.computeTransforms(...)`, applies the result with
`applyTransforms(...)`, and optionally rebinds constraints.

## Current Relaxation Behavior

Reset relaxation means stepping AGX immediately around reset so contacts,
constraints, motors, and terrain interactions can settle before the first policy
observation. Today this behavior is split across several places:

- `KomatsuExcavator.reset()` performs relaxation during
  `InteractiveScene.reset()`. It restores cached bodies and constraints, locks
  motors at zero speed, sends zero velocity targets through the joint interface,
  calls `sim.stepForward()` 60 times, and unlocks the motors.
- `Forwarder895.reset()` performs relaxation during `InteractiveScene.reset()`.
  It restores cached bodies and constraints, locks motors at zero speed, calls
  `sim.stepForward()` 5 times, and unlocks the motors.
- `agxcave.agxenvs.mdp.events.relax_system()` performs event-driven
  relaxation. It sets the simulation timestamp to zero, calls `sim.stepTo(t)`,
  and sets the timestamp back to zero.
- `TerrainModel.reset()`, sensor resets, rigid-body resets, and `Franka.reset()`
  do not currently step the simulation.

The main consequence is that `scene.reset()` can settle the restored baseline
before reset events apply episode-specific randomization. A task can add
`relax_system` as a reset event to settle after randomization, but that stepping
is still hidden inside `EventManager.reset()` and depends on event ordering.

## Desired Reset Separation

The target design is a two-phase reset followed by one explicit relaxation
phase:

1. Restore phase: `scene.reset()` restores canonical state only. Terrain
   restores terrain-owned state. Each asset restores a fixed, known-good
   baseline snapshot. Asset controllers and sensors clear their reset-time
   state. No simulation stepping is allowed, and no event should overwrite the
   cached baseline snapshot.
2. Episode initialization phase: `EventManager.reset()` applies per-episode
   changes such as random joints, random root poses, terrain randomization,
   material randomization, and target sampling. These changes are episodic and
   must not call `_cache_body_transforms()` or otherwise make sampled episode
   state the next reset baseline.
3. Relaxation phase: `scene.relax_reset()` owns all reset-time stepping. The
   scene asks assets to prepare for relaxation if needed, for example by locking
   motors at zero speed or clearing temporary forces. The scene steps the
   simulation, asks participating assets whether they are relaxed, and accepts
   the reset only after all required participants report a relaxed state for the
   configured number of consecutive steps. The scene then asks assets to
   finalize relaxation, for example by unlocking motors.

The asset hooks should separate mechanics from convergence:

- `prepare_reset_relaxation()` and `finalize_reset_relaxation()` are lifecycle
  hooks. They let an asset handle mechanics the scene should not know about,
  such as zero-speed motor locks.
- `reset_relaxation_status()` is the convergence hook. It lets an asset define
  when its own reset state has settled and report the metrics that are still
  failing.
- Fixed step counts are only safety budgets or compatibility fallbacks. They do
  not answer whether the scene is physically relaxed.
- An asset that needs prepare/finalize behavior should also provide a status
  hook or `RelaxedCfg`; otherwise the scene can step centrally but cannot know
  when that asset has settled.

A generic velocity-based relaxed configuration is a useful first criterion for
assets whose relevant AGX bodies can be named:

```python
@configclass
class ResetRelaxationCfg:
    enabled: bool = True
    max_steps: int = 120
    stable_steps: int = 3
    min_steps: int = 0
    fail_on_unstable: bool = True


@configclass
class RelaxedBodyCfg:
    body: str
    max_linear_velocity: float = 0.05
    max_angular_velocity: float = 0.05


@configclass
class RelaxedCfg:
    enabled: bool = True
    bodies: tuple[RelaxedBodyCfg, ...] = ()
    required: bool = True
```

For an articulation, each `RelaxedBodyCfg.body` can name a body inside the
assembly. The asset evaluates the listed bodies with `getVelocity()` and
`getAngularVelocity()` and reports relaxed only when all configured bodies are
below their configured velocity thresholds. More specialized assets can add
custom criteria, but the scene remains the owner of stepping and aggregation.

The intended environment reset order is therefore:

```python
self.scene.reset()
self.event_manager.reset()
self.scene.relax_reset()
# compute observations, rewards, costs, and termination state
```

That ordering keeps baseline restoration deterministic, keeps episodic
randomization explicit, and makes all reset stepping visible in one scene-owned
method.

## How Assets Are Handled

Asset reset is opt-in and polymorphic. `InteractiveScene.reset()` simply calls
`reset()` on every asset that implements it. There is no common `AssetBase.reset`
method.

Current asset behavior:

- `RigidBody` assets restore their configured initial transform and velocities.
- `RigidBodyCollection` delegates reset to its child assets and restores the
  collection assembly pose.
- `Articulation` subclasses implement their own reset. They restore cached AGX
  body transforms, constraint state, and assembly pose. Today the excavator and
  forwarder vehicle articulations also run hidden relaxation steps from inside
  `reset()`.
- `LogPile` randomizes child log order and positions on reset. Individual logs
  only clear velocities.
- `MeshObject` does not implement a default `reset()`. It is not automatically
  restored by `InteractiveScene.reset()`. Tasks that need a mesh object reset,
  such as the rock-capturing stone, use a reset event like
  `reset_asset_state_uniform`.

Articulation body transforms are cached only during asset initialization and
then used as the stable baseline for `reset()`. Reset events must not recache
those transforms after calling `asset.set_joint_positions(...)`; doing so makes
the sampled episode state the next reset baseline and can accumulate relaxation
drift across episodes. `_cache_body_transforms()` raises if called after asset
initialization.

## What Reset Does Not Do

Normal episode reset does not:

- destroy and recreate `agxSDK.Simulation`;
- reload OpenPLX files;
- call `Simulation.cleanup(...)`;
- automatically reset when `step()` returns `terminated` or `truncated`;
- guarantee that every asset returns to `cfg.init_state`, because assets without
  a `reset()` method rely on reset events or custom code.

Full AGX teardown happens in `ManagerBasedEnv.close()`, where
`SimulationContext.close()` calls `sim.cleanup(agxSDK.Simulation.CLEANUP_ALL,
False)`.

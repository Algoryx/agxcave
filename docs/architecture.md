# Architecture

This document gives an outline of AGXCave's high-level concepts and architecture.

## Main Modules

- `agxcave.agxenvs` contains the reusable environment framework. This includes
  `ManagerBasedEnv`, simulation setup, scenes, assets, sensors, terrains,
  managers, control helpers, and reusable MDP (Markov Decision Process)
  functions.
- `agxcave.agxtasks` contains concrete task definitions and Gymnasium
  registration. Tasks compose the reusable environment pieces into registered
  task IDs such as robot manipulation, excavation, and forwarding tasks.
- `agxcave.agxrl` contains training and data workflow integrations, including
  Stable-Baselines3, Safe RL, and LeRobot support.
- `agxcave.cli` contains command line entry points for listing tasks, running
  random agents, training policies, playing policies, and creating standalone
  AGXCave projects.

## Relationship to Isaac Lab

AGXCave intentionally follows several Isaac Lab design patterns to make the
transition from Isaac Lab to AGXCave smooth.

The main differences are in the simulation backend and object model. AGXCave
uses AGX Dynamics and OpenPLX, so scenes, assets, sensors, terrains, reset
behavior, and teardown are implemented around AGX objects and AGX lifecycle
requirements rather than Omniverse/USD objects.

The main similarities are:

- the `ManagerBasedEnv` runtime environment pattern
- declarative `XXXCfg` config classes
- separate managers for actions, observations, rewards, commands, events, terminations, curricula, etc.
- `*TermCfg` objects that point to functions/classes with parameters.
- Reusable MDP functions used by configs instead of putting all task behavior in one env class.
- Gymnasium task registration pointing to an env class plus config.
- Hydra/config parsing utilities and some SB3/RL wrapper patterns.

## Tasks, Scenes, and Assets

A task is a named problem definition registered with Gymnasium, for example
`agxcave/Lift-Cube-Franka-v0`. The registration points to `ManagerBasedEnv` and
an environment config. At runtime, `gym.make(...)` creates a `ManagerBasedEnv`
instance from that config.

The task config selects which scene, assets, managers, and MDP terms are active.
Scenes assemble AGX-backed scene objects such as articulations, rigid bodies,
rigid-body collections, mesh objects, contact materials, sensors, frames, and terrain.
Independent world-space frames use `FrameCfg` / `Frame` and the typed
`scene.frames` registry. See [scene frames](scene_frames.md) for pose conventions,
lifecycle and migration from `target_position`.

Articulations are reusable articulated objects such as robots, vehicles, or tools.

Managers turn configured MDP terms into runtime behavior. They apply actions,
compute observations, rewards, costs, commands, terminations, events,
curricula, and teleoperation state against the active environment and scene.

Relative task-space position and pose actions resolve their scaled displacement
against the measured end-effector pose once in `process_actions()`. All inner
physics steps pursue that fixed target. A new action references the latest
measured pose, even if the previous target has not been reached. Rotational
increments use base-frame rotation vectors in radians and left-multiply the
measured quaternion. With `constrain_orientation=True`, relative and absolute
position actions hold orientation measured at action arrival. Absolute pose commands also resolve their target during
processing. Position and pose actions initialize their target to the current
pose (or position when orientation is unconstrained) and restore it on reset. Velocity actions initialize
and reset their velocity target to zero. Each subclass resolves its generic target
during processing and uses it directly during application. Targets are always defined.

This corrects the earlier behavior that reapplied each delta on every physics
step. Existing policies or teleoperation settings that relied on that repeated
application may need their action scale retuned for the policy update rate.

Rigid-body collections own and manage their member assets.

`InteractiveScene` assembles assets, terrain, contact materials, and sensors
from the scene config and coordinates their lifecycle. Managers and MDP terms
access these objects through the scene's common and category-specific registries.
`SimulationContext` provides the simulation, application, and graphics root
used by the scene and handles simulation teardown.

```mermaid
flowchart TD
    A[Task: Gymnasium ID and config] --> B[ManagerBasedEnv]
    C[agxcave.agxrl] -->|uses registered task IDs| A
    B -->|builds and owns| D[Scene]
    B -->|builds and runs| E[Managers]
    D --> F[Assets]
    D --> G[Sensors]
    D --> H[Terrain]
    E -->|read and update configured objects| D
```

## Config and Runtime Objects

AGXCave uses `XXXCfg` classes to declare what should be built and `XXX` runtime
classes to implement behavior. For example, an asset config declares the asset's
source, initial state, and options; the corresponding asset class loads the AGX
objects, exposes runtime methods, and owns lifecycle behavior such as `close()`.

Root configuration classes inherit `ConfigBase` from
`agxcave.agxenvs.utils.configclass` and retain the `@configclass` decorator:

```python
from agxcave.agxenvs.utils.configclass import ConfigBase, configclass


@configclass
class ExampleCfg(ConfigBase):
    count: int = 1
```

`ConfigBase` implements `copy()`, `replace()`, `to_dict()`, `from_dict()`, and
`validate()` with typed signatures. Both `copy()` and `replace()` return the
concrete config type, preserving subclass fields in Python and Pyright. They use
`dataclasses.replace()` and the existing config initialization chain, including
mutable-member copying. `to_dict()` converts nested members recursively, while
`from_dict()` updates the existing config and its nested configs in place.

Subclasses inherit these helpers through their config parent; independent nested
config classes also need `ConfigBase`. Existing decorator-only configs retain
the runtime helper API, but need the base to expose that API to static checking.

`ConfigBase.validate()` recursively rejects fields left as `MISSING`. Config
classes may add their own `validate()` method for local invariants; `@configclass`
wraps it so the generic required-field check runs first. Custom validators do not
need to call `super()` to get that check, but may call it to run parent-specific
validation. The generic validator returns an empty list on success, while a
wrapped custom validator returns `None`.

Runtime owners call validation when they consume a config. For example,
`ManagerBasedEnv` validates `ManagerBasedEnvCfg` during construction, asset
classes validate asset configs during initialization, and managers validate term
configs while resolving callables and parameters.

## Close Callchain

Some python constructs like StepEventListeners from AGX prevent pythons garbage collection from releasing memory. This is not a problem in typical use when loading models once, but for large models (like the ones used in AGXCave) that are repeatedly being reloaded (like when using pytest) it can cause memory issues.

AGXCave therefore uses a close callchain on teardown with entrypoints at ManagerBasedEnv, the callchain typically looks like this:

```
ManagerBasedEnv.close()
  command_manager.set_debug_vis(False)
  scene.close()
    viewer.close()
    sensor.close()
    frame.set_debug_vis(False)
    asset.close()
      Forwarder895.close()
        EngineControl.close()
        Articulation.close()
      Articulation.close()
        joint_interface.close()
          signals.close()
    terrain.close()
  SimulationContext.close()
    call agxSDK.Simulation.cleanup(...)
```

Environment construction registers cleanup as resources are acquired. If later
construction fails, completed scene resources are closed and simulation teardown
is attempted. `InteractiveScene` also closes successfully constructed entities
if its own construction fails.

Environment and scene cleanup attempt every registered stage even when an earlier
stage raises. Failures propagate, with earlier failures retained in exception
chains. Repeated `ManagerBasedEnv.close()` calls are harmless, including after a
close attempt raises; they do not retry cleanup. Native simulation cleanup errors
propagate without clearing the simulation reference or singleton reservation.
Successful native cleanup releases that reservation.

### Close Callchain in pytest

Tests may allocate entities directly instead of constructing an environment.
Register cleanup immediately after each successful construction using
`CleanupStack`. Callbacks run in reverse order, so the articulation closes
before the simulation context. If articulation construction or cleanup raises,
simulation cleanup is still attempted.

```python
from agxcave.agxenvs.utils.cleanup import CleanupStack

with CleanupStack() as cleanup:
    sim_ctx = SimulationContext(...)
    cleanup.callback(sim_ctx.close)
    robot = Articulation(FRANKA_PANDA_CFG.copy())
    cleanup.callback(robot.close)
    # Exercise the robot here.
```

### pytest memory report

It is possible to get a memory report from pytest by using `--mem-report`, e.g. `uv run pytest --mem-report`, top ten looked like below as of 2026-09-02.
Note that delta is not 0, the reason for this is not traceable from python but is related to the Python-C++ bridge. For now the graph below can be used to compare whether tests have incurred additional memory leaks.

```bash
==================================================================================== RSS memory by test =====================================================================================
 delta MiB  after MiB  before MiB  test
    1276.3     1935.7       659.4  tests/test_events.py::test_reset_joints_from_range_event_randomizes_panda_joint4_across_episodes
    1246.3     3182.0      1935.7  tests/test_forwarder_openplx_memory.py::test_forwarder_openplx_repeated_load_memory
     634.4     4731.8      4097.5  tests/test_kinematic_chain.py::test_kinematic_chain_fk_world_matches_panda_ee_frame
     389.8     6272.6      5882.8  tests/test_unitree_assets.py::test_unitree_articulations_expose_configured_joints_and_signals[g1_with_hand]
     260.8     3444.1      3183.2  tests/test_init_and_close_env.py::test_init_and_close_env_smoke[agxcave/Excavator-Reach-3d-v0]
     239.6     5843.0      5603.3  tests/test_unitree_assets.py::test_unitree_articulations_load[g1_with_hand]
     230.4     3851.2      3620.9  tests/test_init_and_close_env.py::test_init_and_close_env_smoke[agxcave/Lift-Cube-Franka-v0]
     183.3     5073.8      4890.4  tests/test_task_space_actions.py::test_task_space_position_action_relative_targets_resolve_base_frame_delta_target
     152.2     5603.3      5451.1  tests/test_unitree_assets.py::test_unitree_articulations_load[g1]
     126.5     4857.8      4731.3  tests/test_kinematic_chain.py::test_kinematic_chain_ik_round_trip_from_current_fk_pose
```


## Episode reset lifecycle

`ManagerBasedEnv.reset()` computes curriculum using the completed episode's scene
state, counters, and manager statistics before resetting the scene. A curriculum
that changes generation inputs must update those inputs during `compute()`.
Trenching's difficulty curriculum synchronizes its terrain recipe this way.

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

Scene relaxation runs before `scene.reset_sensors()` invalidates sensor caches
and resets their clocks, ensuring initial observations and manager baselines
sample the settled state. Manager bookkeeping then resets in the following order
before teleoperation and observation reset:

1. action
2. reward/cost
3. curriculum
4. command
5. event
6. termination

Event bookkeeping collects/clears metrics and resets stateful event terms after
dependent reward/cost terms have captured the settled scene. Teleoperation
resets next. Episode counters clear after these callbacks while lifetime
counters are preserved. Observation reset then initializes history with exactly
one sample at episode step zero, followed by reward/cost evaluation at `dt=0`.
That evaluation still calls terms and can update their internal state.

Curriculum computation precedes command reset, so updated ranges on the live
command term are used when commands are resampled for the next episode. Command
terms also sample during construction to make commands immediately available;
the first environment reset samples again. A manual command override is preserved
instead of resampling until the override is cleared.

`EventManager.reset()` does not execute events. Direct callers that previously used
it for randomization must call `apply("reset")` separately, after resetting the
scene. Event application retains metrics until the following bookkeeping reset.

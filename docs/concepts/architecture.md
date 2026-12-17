# Architecture

This document gives an outline of AGX Cave's high-level concepts and architecture.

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
  AGX Cave projects.

## Relationship to Isaac Lab

AGX Cave intentionally follows several Isaac Lab design patterns to make the
transition from Isaac Lab to AGX Cave smooth.

The main differences are in the simulation backend and object model. AGX Cave
uses AGX Dynamics and OpenPLX, so scenes, assets, sensors, terrains, reset
behavior, and teardown are implemented around AGX objects and AGX lifecycle
requirements rather than Omniverse/USD objects.

Both projects share several design patterns.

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
`scene.frames` registry. See [scene frames](../reference/scene_frames.md) for pose conventions,
lifecycle and migration from `target_position`.

Articulations are reusable articulated objects such as robots, vehicles, or tools.

Managers turn configured MDP terms into runtime behavior. They apply actions,
compute observations, rewards, costs, commands, terminations, events,
curricula, and teleoperation state against the active environment and scene.

See [Task-space actions](../reference/task_space_actions.md) for target processing,
coordinate conventions, and reset semantics.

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


## Configuration model

`XXXCfg` classes declare inputs; their runtime owners implement the behavior.
Task variants specialize configs, and managers resolve configured MDP terms.
See [The configuration model](configuration.md) for inheritance, copying and validation.

## Environment lifecycle

Environment construction validates the selected configuration and creates the
simulation, scene and managers. Policy steps process actions and advance physics,
then compute observations, rewards and termination flags.

Episode reset prepares curriculum inputs, restores the scene, applies reset events,
settles it, and resets managers before producing the initial observation.
The caller decides when to reset after termination. See [Episode reset](../reference/reset.md)
for the exact sequence and state ownership.

Close the environment when finished. Explicit teardown releases listeners and
simulation resources that Python garbage collection alone may retain. Lower-level
callers must close the objects they create; see [Resource teardown](../reference/teardown.md).

[All concepts](../README.md#concepts)

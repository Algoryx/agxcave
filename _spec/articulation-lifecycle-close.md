# Articulation Lifecycle Close

## Goal

Add a lean explicit teardown path for articulation assets so AGX/OpenPLX objects and Python `StepEventListener` subclasses are released before `SimulationContext` cleans up the AGX simulation.

## Reason

Repeated environment construction can retain memory because some articulation-owned objects are registered into AGX from Python and are not reliably released by Python garbage collection alone. In particular, `JointInterface` and `Signals` are `agxSDK.StepEventListener` subclasses. AGX/SWIG disowns these listener objects during construction, so a listener can stay alive even when Python-visible referrers are gone.

The current environment close path calls `SimulationContext.close()` before deleting the scene. That means scene assets lose the chance to unregister their listeners and drop OpenPLX references while the simulation is still valid.

## Close Call Chain

The intended shutdown order is:

```text
ManagerBasedEnv.close()
  viewer.close()
    remove FollowViewer from the simulation, if one was registered
    drop viewer references to sim/app/root/listener
  scene.close()
    sensor.close()
    asset.close()
      Forwarder895.close()
        remove EngineControl from the simulation
        close EngineControl
        Articulation.close()
      Articulation.close()
        joint_interface.close()
          remove JointInterface from the simulation
          signals.close()
            remove Signals from the simulation
            drop OpenPLX scene, signal queue, interface, and signal caches
          drop controller, joint, articulation, config, and simulation references
        remove merged body from the simulation, if present
        remove OpenPLX assembly from the simulation
        drop OpenPLX load result, assembly, body, constraint, material, and kinematic-chain references
    terrain.close()
    remove scene target frame from the simulation, if present
    clear scene dictionaries and simulation-context reference
  SimulationContext.close()
    drop viewer/root/timer references
    call agxSDK.Simulation.cleanup(...)
    clear the process singleton
```

The important invariant is that `scene.close()` runs before `SimulationContext.close()`, because assets and listeners need a live simulation in order to unregister AGX objects explicitly.

## Implementation Steps

1. Add no-op `close()` lifecycle methods to scene-owned base types.
2. Add `InteractiveScene.close()` to close sensors, assets, terrain, and clear scene-owned references.
3. Change `ManagerBasedEnv.close()` to close the scene before `SimulationContext.close()`.
4. Add `Articulation.close()` to close its joint interface, remove merged body/assembly handles, and drop OpenPLX/cache references.
5. Add `JointInterface.close()` and `Signals.close()` to unregister listeners and drop references they hold.
6. Add focused tests for call order and reference clearing using lightweight fakes.

## Verification

- Run `uv run ruff format`.
- Run `uv run ruff check`.
- Targeted pytest command, after confirmation because AGX tests can take time:
  `uv run pytest -k "close"`

## Decisions

- Do not rely on `__del__` for AGX teardown.
- Keep AGX process ownership in `SimulationContext`.
- Keep asset/listener ownership in scene and asset classes.
- Use explicit base-class lifecycle methods instead of scene-level ad hoc method discovery.
- Initialize optional lifecycle state up front and use direct attributes in teardown.
- Leave broader non-articulation AGX object cleanup for a separate pass unless profiling still shows retained memory.

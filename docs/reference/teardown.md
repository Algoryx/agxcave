# Resource teardown


Some python constructs like StepEventListeners from AGX prevent pythons garbage collection from releasing memory. This is not a problem in typical use when loading models once, but for large models (like the ones used in AGX Cave) that are repeatedly being reloaded (like when using pytest) it can cause memory issues.

AGX Cave therefore uses a close callchain on teardown with entrypoints at ManagerBasedEnv, the callchain typically looks like this:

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

Articulations keep their OpenPLX `LoadResult` alive while in use so signal dispatch
remains available. Their `close()` methods release that result after closing
signal listeners, even if Python still references the articulation. Imported
rigid bodies do not use signal dispatch and release the result immediately after
extracting the body. This avoids retaining large native scenes unnecessarily or
waiting for garbage collection. Simulation teardown also clears agxRender's
global visuals before cleaning up the AGX simulation.

## Close Callchain in pytest

During normal execution the close callchain is invoked from `ManagerBasedEnv.close()`, but tests may allocate entities further down in the call chain and therefore need to make sure those entities are closed properly, see example below or existing tests

```
try:
    sim_ctx = SimulationContext(...)
    robot = Articulation(FRANKA_PANDA_CFG.copy())
finally:
    robot.close()
    sim_ctx.close()
```


## Measuring test memory

Run `uv run pytest --mem-report` to compare memory deltas after changes.
The memory watcher forces garbage collection before and after each test. Also
verify suspected leaks without `--mem-report`: forcing collection can mask
resources that `close()` should release immediately.
See the [dated memory investigation](../development/memory-report-2026-09-02.md)
for historical measurements; those numbers are not current acceptance thresholds.

[All reference](../README.md#reference)

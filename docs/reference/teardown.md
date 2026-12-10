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

Environment construction registers cleanup as resources are acquired. If later
construction fails, completed scene resources are closed and simulation teardown
is attempted. `InteractiveScene` closes successfully constructed entities if its
own construction fails.

Environment and scene cleanup attempt every registered stage even when an earlier
stage raises. Failures propagate with earlier failures retained in the exception
chain. Only the first call to `ManagerBasedEnv.close()` attempts cleanup, even if
that attempt raises. `SimulationContext.close()` propagates native cleanup errors
and clears the simulation reference and singleton reservation only after native
cleanup succeeds.

## Close Callchain in pytest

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
    # Use the robot here.
```


## Measuring test memory

Run `uv run pytest --mem-report` to compare memory deltas after changes.
The memory watcher forces garbage collection before and after each test. Also
verify suspected leaks without `--mem-report`: forcing collection can mask
resources that `close()` should release immediately.
See the [dated memory investigation](../development/memory-report-2026-09-02.md)
for historical measurements; those numbers are not current acceptance thresholds.

[All reference](../README.md#reference)

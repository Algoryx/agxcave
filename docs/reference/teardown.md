# Resource teardown

AGX step event listeners can retain references to Python and native objects
across model reloads. Explicit cleanup releases those references, which is
especially important to prevent memory issues when tests repeatedly create and
close environments.

`ManagerBasedEnv` owns its scene and simulation context. After successful
construction, teardown follows this order.

```
ManagerBasedEnv.close()
  command_manager.set_debug_vis(False)
  scene.close()
    viewer.close() if a viewer was created
    for each sensor in reverse build order
      sensor.close()
    for each asset, terrain, or frame in reverse build order
      asset.close(), terrain.close(), or frame.set_debug_vis(False), as applicable
    scene_decorator.close()
  SimulationContext.close()
    app.endSession() if an application was created
    agxRender.clearScene()
    sim.cleanup(agxSDK.Simulation.CLEANUP_ALL, False)
  release the environment's references to the scene and managers
```

Assets, terrain, and frames share one build phase and can be interleaved in the
scene config. For example, declaring an asset, a frame, then terrain runs their
cleanup in the order terrain, frame axes, asset.

When you construct an `InteractiveScene` directly, close it while its simulation
and renderer are still available. A context created with
`SimulationContext.create_from_agx_env()` borrows the underlying simulation and
application. Their owner handles native teardown.

Step listeners unregister themselves in `DeallocateableStepEventListener.close()`
before clearing their Python state. This prevents AGX from invoking closed
listeners if the caller keeps stepping the simulation after scene close or
construction rollback.

Articulations keep their OpenPLX `LoadResult` alive while in use so signal
dispatch remains available. Their `close()` methods release that result after
closing signal listeners, even if Python still references the articulation.
Imported rigid bodies do not use signal dispatch and release the result
immediately after extracting the body. This avoids retaining large native scenes
unnecessarily or waiting for garbage collection. Simulation teardown also clears
agxRender's global visuals before cleaning up the AGX simulation.

`ManagerBasedEnv` and `InteractiveScene` register cleanup as soon as each owned
object finishes construction. Both run the registered resource callbacks in
reverse acquisition order during construction rollback and normal teardown. If
scene construction fails, the scene unwinds its own stack before the environment
closes the simulation context.

OpenPLX cameras validate the signal interface and outputs before attaching
the lock joint. Camera close releases the control interface and load result.
The simulation owner removes native objects and visuals during teardown,
including any created before camera construction failed.

Each stack attempts every registered callback once, even if an earlier callback
raises. Earlier failures are retained in the exception chain.
`SimulationContext.close()` runs its native teardown steps sequentially and
propagates any failure immediately. It clears the simulation reference and
singleton reservation after native cleanup succeeds.

## Close Callchain in pytest

Register cleanup for the highest-level resource the test creates, such as
`env.close()` for an environment. A fixture owns the cleanup of any resources it
provides. A test that creates both a standalone articulation and its simulation
context registers both callbacks with `CleanupStack`, so the articulation closes
first. If articulation construction or cleanup raises, context cleanup is still
attempted.

```python
from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.assets.Franka.franka import FRANKA_PANDA_CFG
from agxcave.agxenvs.sim import SimulationCfg, SimulationContext
from agxcave.agxenvs.utils.cleanup import CleanupStack

with CleanupStack() as cleanup:
    sim_ctx = SimulationContext(SimulationCfg(headless=True, render_interval=0), agx_args=None)
    cleanup.callback(sim_ctx.close)
    robot = Articulation(FRANKA_PANDA_CFG.copy())
    cleanup.callback(robot.close)
    # Use the robot here.
```


## Measuring test memory

Run `uv run pytest -n 0 --mem-report` with `psutil` installed to compare per-test
RSS deltas in a single process. The memory watcher forces garbage collection
before and after each test. Also verify suspected leaks without `--mem-report`,
since forced collection can mask resources that `close()` should release immediately.
See the [dated memory investigation](../development/memory-report-2026-09-02.md)
for historical measurements; those numbers are not current acceptance thresholds.

[All reference](../README.md#reference)

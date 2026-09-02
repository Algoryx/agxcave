# Architecture


## Close Callchain

Some python constructs like StepEventListeners from AGX prevent pythons garbage collection from releasing memory. This is not a problem in typical use when loading models once, but for large models (like the ones used in AGXCave) that are repeatedly being reloaded (like when using pytest) it can cause memory issues.

AGXCave therefore uses a close callchain on teardown with entrypoints at ManagerBasedEnv, the callchain typically looks like this:

ManagerBasedEnv.close()
  viewer.close()
  scene.close()
    sensor.close()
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

### Close Callchain in pytest

During normal execution the close callchain is invoked from `ManagerBasedEnv.close()`, but tests may allocate entities further down in the call chain and therefore need to make sure those entities are closed properly, see example below or existing tests

```
try:
    sim_ctx = SimulationContext(...)
    robot = Articulation(FRANKA_PANDA_CFG.copy())
finally:
    robot.close()
    sim_ctx.close()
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

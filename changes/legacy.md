  - Add scaled `--realtime` pacing to play, random, teleoperation, and LeRobot dataset collection; visible collection defaults to real time and headless collection to unpaced.
    - Breaking change: Import `RealtimeWrapper` and `optional_realtime_wrapper` from `agxcave.agxenvs.realtime_wrapper` instead of `agxcave.agxrl.sb3.wrappers`.
  - Add typed scene asset registries and optional target positioning.
  - Breaking change: Scene registries are read-only; terrain and target frame use getter properties. Register entities through scene configs.
  - Breaking change: Rename `InteractiveScene.update()` to `update_overlay()`.
  - Enable parallel pytest workers to speed up pytest
  - Improve scene configuration errors and support custom scene decorators. Scenes now manage viewer creation and cleanup.
  - Store new SB3 and LeRobot training runs under `agxcave_outputs/{sb3,lerobot}/`, grouping SB3 runs by task then experiment, and LeRobot runs by policy then task, with Hydra metadata alongside models and training metrics. SB3 resumes write TensorBoard events into the selected new run. Explicit model paths remain supported.
    - Check occupied destinations before Hydra writes run or sweep metadata, preserving existing files when a run is rejected. LeRobot still permits explicit overwrite and resume.
    - LeRobot supplies task lookup and Hydra output defaults automatically; recipes can omit `run_dir`, `sweep_dir`, and the `hydra` output block. Explicit YAML and command-line overrides retain precedence. The output-default helper is independent of AGX simulation imports.
    - LeRobot's default output paths require a versioned task ID in local dataset metadata (`robot_type`); set `task=<task-id>` explicitly for imported datasets or unavailable metadata. Existing explicit output/model paths remain supported.
  - Breaking change: Update IMU.
    - Replace the asset-level `InertialMeasurementUnit` with `IdealIMU`, a scene
      sensor for pose and motion measurements with configurable sampling. Configure
      it with `IdealIMUCfg` and access it through `scene.sensors` using its
      configured key. Saved excavator and forwarder `env.yaml` files need the
      sensor and observer frame configured; forwarders also need a roll adjustment
      of -pi/2. Observer-frame transform helpers are available in `agx_math`.
    - Rename `robot_ypr`, `robot_pitch_from_ypr`, and `robot_yaw_from_ypr`
      observations to `imu_ypr`, `imu_pitch_from_ypr`, and `imu_yaw_from_ypr`.
      These observations and `chassis_stability_penalty` take `imu_cfg` instead
      of `robot_cfg`, for example `SceneEntityCfg("imu")`.
  - Added SAC support for SB3.
  - Breaking change: SB3 PPO agent entry point has been renamed from `sb3_cfg_entry_point` to `sb3_ppo_cfg_entry_point`.

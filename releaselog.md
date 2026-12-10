# Releases

0.1.30 (2026-12-07):
  - Add named rectangular area lights to SceneDecoratorCfg for broad indoor lighting. SceneDecorator creates the configured lights and releases them when the scene closes. Light configurations support YAML round-tripping and overrides without changing default scene lighting when no extra lights are configured.
  - Share sandy worksite environment lighting with the sun direction aligned to the environment map's visible sun and rendering effects across excavator tasks, with finer-grained sand texture scaling configured directly in each task. Add peripheral hills using the native Donut heightfield recipe while retaining existing terrain curricula. Refine the base Komatsu model with muted matte mustard paint and a weathering texture on CAD meshes with existing UVs, blue-green window tint and a worn-steel bucket finish with distinct dark-painted frames, dusty rollers, worn sprockets and separate inner-link and ground-pad materials. Keep camera positions and excavator mechanics unchanged. Update the terrain guide for agxRender, particle rendering options and shared excavator appearance settings.
  - Refine default GoFa and Schunk OpenPLX finishes with grey/white robot paint, separate joint and flange materials, a satin metallic gripper housing, bright steel fingers and a matte camera bracket. Preserve existing detail colours, robot mechanics and finger geometry across control and tool variants.
  - Honor partial transparency authored in OpenPLX materials by selecting alpha blending when loading their visuals with agxRender, while leaving opaque materials unchanged. This restores the Komatsu cabin window transparency. Keep the application workaround temporary pending native material-mapping support for constant opacity and alpha maps by default.
  - Remove the unused legacy enable_shaders option from SceneDecoratorCfg and update task, script and test configurations. agxRender always uses shaders.
  - Expose rendering effects, shadow settings, HUD visibility, eye adaption and depth-of-field controls through SceneDecoratorCfg, with explicit agxRender defaults for effect switches and documented configuration fields. Apply configured lighting with skyboxes, make environment maps opt-in and allow hiding scene information independently of camera images.
  - Let deformable terrain GPU soil particles inherit the terrain surface material by default. Configure material sources and optional particle-bound or voxel-grid upsampling through Hydra-compatible enums in DeformableTerrainCfg. Create the terrain renderer during initialization and reuse it across resets. Remove unused specular-color, gamma and legacy particle-mesh rendering controls.
  - Refine WARA prop materials against setup photographs with matte, subtly scuffed blue plastic bins, felt divider screens, polished rack tubes, realistic part finishes and pale unfinished pallet timber. Add independent grain placement to pallet boards and layers. Bundle textures beside their assets and author UV coordinates without changing mesh vertices, normals, topology, masses or collision geometry.
  - Improve WARA challenge and easy-lift lighting with two broad neutral ceiling lights, stronger environment fill and a weaker directional key. Disable screen-space reflections to prevent rack flicker. Add a static smooth grey floor with a feathered backdrop transition and an open welded robot stand with worn grey steel finishes. Route red-and-white warning tape behind the robot and outside the left screens, with green backing on the rear branch only. Package workshop JPEG backgrounds.
  - Fix the Rock Capturing curricula so episode resets use the scheduled rock and excavator starting ranges.
  - Breaking change: Remove the `AgxCaveRobot.viewer_has_closed()` API.
  - Finalize SB3 playback recordings through agxRender and report the WebM output path.
  - Support explicit alpha versions in the release preparation script.

0.1.29 (2026-12-07):
  - Fix reduced render FPS in `realtimeWrapper` caused by waiting a full frame period after each render finishes.
  - Add single-input binary toggles for keyboard and joystick, with configurable initial values and unscaled ±1 output. Use them for WARA gripper teleoperation.
  - Fix missed quick taps and held-input retriggering in teleoperation controls.
  - Add an ideal force/torque sensor that reports a native lock joint's reaction on a configured body in observer axes.
  - Add rendering without advancing physics and use it in RealtimeWrapper to keep the viewer responsive during slow simulation playback.
  - Breaking change: `DelayedImplicitJointControllerCfg.delay` is now a duration in seconds, in order to be independent of command frequency and physics timestep.
  - Assets can now respond to clock changes outside of physics stepping.
  - Seed managed environment RNGs at reset and give each SB3 worker a reproducible, distinct random stream.
    Resumed SB3 training uses the current `agent.seed` for the training process and worker seed calculation.
  - Breaking change: Rename `agxcave/Trenching-v0` and `agxcave/Trenching-Easy-v0` to `agxcave/BucketFilling-v0` and `agxcave/BucketFilling-Easy-v0`. Remove the Trenching Test, Basic Flat, Vision, and Vision Easy tasks.
    - In saved `env.yaml` files for the two renamed tasks, set `curriculums.difficulty.func` to `agxcave.agxtasks.excavator.mdp.curriculums:BucketFillingDifficultyCurriculum` before playback.

0.1.28 (2026-11-23):
  - Release AGX Cave under the BSD 3-Clause license.
  - GoFa: Lower the arm joints' controller damping.
  - WARA teleoperation: Lower gamepad speeds and change the start pose.
  - Scene overlay: Speed up rendered steps with camera observations.
  - Support independent group-level `num_steps` and `flatten_history` overrides for observation terms.
  - Fix the task-space inverse kinematics' orientation error.
  - Add configurable tilt axes for task-space pose actions.
  - Teleoperation: Keyboard key pairs can move while held and Page Up/Down can be mapped.
  - Breaking change: Subclasses of Articulation now override `_initialize_model_components` and `_capture_additional_reset_state` instead of `_initialize_impl`.
  - Prevent races between parallel pytest workers.
  - Breaking change: Remove `MeshObject` and `MeshObjectCfg` in favor of using the similar `MeshRigidBody` and `MeshRigidBodyCfg`.
    - Add `mesh_type` to `MeshRigidBodyCfg` so that previous users of `MeshObjectCfg` can migrate to use `MeshRigidBodyCfg` with `mesh_type="convex"`. The default remains `"trimesh"`.
    - You can now replace the mesh of a `MeshRigidBody`.
    - Add `RigidBody.set_center_of_mass_pose()` and a `position_is_center_of_mass` option to `reset_asset_state_uniform` for positioning rigid bodies by their center of mass.

0.1.27 (2026-11-18):
  - Scene:
    - Replace singleton scene targets with named `FrameCfg` / `Frame` entities, including configurable pose, optional visualization, typed access, reset and cleanup. Reset events and stone goal consumers use live configured frames; command goals retain private markers. Existing `target_position` task configs and saved `env.yaml` files require migration; see `docs/scene_frames.md` (issue #133).
    - Add typed scene asset registries.
    - Breaking change: Scene registries are read-only; terrain uses a getter property. Register entities through scene configs.
    - Breaking change: Rename `InteractiveScene.update()` to `update_overlay()`.
    - Improve scene configuration errors and support custom scene decorators. Scenes now manage viewer creation and cleanup.
  - Breaking change: Update IMU.
    - Replace the asset-level `InertialMeasurementUnit` with `IdealIMU`, a scene sensor for pose and motion measurements with configurable sampling. Configure it with `IdealIMUCfg` and access it through `scene.sensors` using its configured key. Saved excavator and forwarder `env.yaml` files need the sensor and observer frame configured; forwarders also need a roll adjustment of -pi/2. Observer-frame transform helpers are available in `agx_math`.
    - Rename `robot_ypr`, `robot_pitch_from_ypr`, and `robot_yaw_from_ypr` observations to `imu_ypr`, `imu_pitch_from_ypr`, and `imu_yaw_from_ypr`. These observations and `chassis_stability_penalty` take `imu_cfg` instead of `robot_cfg`, for example `SceneEntityCfg("imu")`.
  - Joint controllers:
    - Add configurable velocity and effort command deadbands as inclusive (lower, upper) intervals to implicit joint controllers, including delayed controllers and their mimics.
      - Breaking change: Implicit joint controllers now preserve requested targets when computing outputs. Previously, velocity limiting overwrote the stored target velocity; clipping and deadband filtering now affect only the computed output, leaving targets and delayed command history unchanged, even when deadbands are disabled.
      - Breaking change: Replace implicit controller `velocity_limit` with a `velocity_limits=(lower, upper)` interval. Each bound is independently optional, with nonpositive lower and nonnegative upper bounds.
    - Breaking change: Replace delayed joint controller `min_delay` and `max_delay` with a fixed `delay` in simulation steps. Excavator defaults use the mean of the former delay ranges, rounded to whole steps with halves rounded up.
    - Respect both values of implicit-controller zero-speed motor locking at construction and reset, overriding native model settings while preserving position-actuator support.
    - Add configurable CSV lookup mappings for joint position and velocity commands, with named columns, output scaling and offsets, and explicit out-of-range handling.
  - Fix reset leaving stale angle state in articulations, which could make the forwarder's grapple fail reset relaxation after a wild episode.
    - `reset_hinge_angle_history` clears the turn count of every rotational 1-DOF constraint, not only of hinges. This covers the ranges and actuators that OpenPLX creates as separate constraints.
    - `reset_powerline` can restore shaft transforms recorded with the new `powerline_shaft_transforms`.
    - Add `Articulation._reset_internal_state()`, called by `reset()` before the joint controllers are reset. `Forwarder895` uses it to restore its powerline shafts' rotation and zero their velocity, which its reset did not do before.
  - Share reset relaxation motor locking through `ArticulationCfg.lock_motors_during_relaxation`, enabled by default for the Komatsu excavator and forwarder, and disabled by default for other articulations.
  - Move the forwarder's wheel motor limits and rolling resistance into OpenPLX. Each wheel hinge now uses its own tire radius when calculating rolling resistance.
  - Add abstract property `ActionTerm.raw_actions`, required by `last_action()`.
  - Add per-term observation history configured with `num_steps` and `flatten_history`, using bounded deque buffers, oldest-to-newest outputs, and first-sample filling on reset. Update observation spaces, policy wrappers, and LeRobot collection for history outputs.
  - Materials:
    - Reuse registered rigid-body materials by name so contact-material settings apply consistently across assets.
    - Breaking change: Remove `ContactMaterialCfg.mode`. Contact materials now always reuse an existing material pair or create it if missing, then apply configured settings. Remove `mode` from existing configurations.
  - Update wood-log assets:
    - Support segmented procedural logs with bends and taper using `SegmentedGeometryCfg`.
    - Breaking change: Use shape-specific configs instead of setting `class_type` on `WoodLogCfg`. For example, replace `WoodLogCfg(class_type=CylinderLog, ...)` with `CylinderLogCfg(...)`.
    - Breaking change: All log shapes now use the local Y axis as their longitudinal axis, including mesh logs. For existing `MeshLog`, `MultiSkewLog`, and `TestLog` poses or saved transforms, apply a local -90° rotation about Z to preserve the former longitudinal direction and check the resulting shape orientation. Legacy pile files are not automatically rotated. Review endpoint-dependent code: the previous endpoint calculation used local X even for some Y-aligned shapes.
    - Support seeded pile generation and individually configured logs with fixed pile-relative poses through `LogPileCfg`.
    - Preserve each log's material name and expose all configured materials for contact-material lookup.
    - Breaking change: Remove `LogPile.apply_material`.
    - Save pile files in a versioned format that preserves geometry settings. The new loader also supports the original format; older AGX Cave versions cannot read the new format.
    - Breaking change: Replace `set_properties` with `set_pose`; add `Log.from_properties` to reconstruct logs from saved properties.
  - Trenching:
    - Fix trenching bucket curl limits: `get_bucket_curl()` returns the hinge angle (rad), but the full and partially filled bucket terminations and the bucket curling reward compared it with cylinder extension limits (m). The limits are now angles (`bucket_curl_angle_threshold` on the terminations), so a curled bucket ends the episode again.
    - Add `soil_particle_size_scaling` to `DeformableTerrainCfg` (default 1.0); Trenching uses 0.5. Policies trained before this change are not directly comparable.
  - WARA scene:
    - Match the WARA gripper mounting and visual materials to the physical workcell.
    - Tune WARA friction for gripping boxes while allowing parts to slide inside them.
  - SB3 and CLI agents:
    - Support SAC in addition to PPO, along with observation group selection, image policies and dictionary policies, including observation clipping and RGB and depth processing.
      - Breaking change: The SB3 PPO agent entry point has been renamed from `sb3_cfg_entry_point` to `sb3_ppo_cfg_entry_point`.
    - Fix: SB3 environments were silently ignoring the seed: `create_sb3_env` now seeds the unwrapped `ManagerBasedEnv` with `seed + rank` and raises a `TypeError` for other environment types.
    - `agxcave play sb3`, `random-agent` and `zero-agent` work without extras: plain `stable-baselines3` is now a core dependency, and importing the SB3 wrappers no longer loads SB3 training code.
      - Split the `learn` extra into `sb3`, `lerobot` and `saferl`; `learn` still installs all of them.
      - `train`, `play lerobot` and `play-async lerobot` exit with an install hint when their extra is missing.
      - Move `pdbpp` from the runtime dependencies to the `dev` group, so installing `agxcave` no longer replaces the standard `pdb` debugger.
    - Add a `zero-agent` CLI command that runs episodes with zero-valued actions.
    - Add `play_mode()` for task-specific playback settings. H1 playback now uses a fixed gait period and the full forward velocity range.
    - Update the random agent:
      - Breaking change: Remove `scripts/random_agent.py`; use `agxcave random-agent <task>` instead.
      - Remove the SB3 episode statistics wrapper from the CLI, so random-agent tasks no longer require a `policy` observation group.
    - Add scaled `--realtime` pacing to play, random, teleoperation, and LeRobot dataset collection; visible collection defaults to real time and headless collection to unpaced.
      - Breaking change: Import `RealtimeWrapper` and `optional_realtime_wrapper` from `agxcave.agxenvs.realtime_wrapper` instead of `agxcave.agxrl.sb3.wrappers`.
    - Store new SB3 and LeRobot training runs under `agxcave_outputs/{sb3,lerobot}/`, grouping SB3 runs by task then experiment, and LeRobot runs by policy then task, with Hydra metadata alongside models and training metrics. SB3 resumes write TensorBoard events into the selected new run. Explicit model paths remain supported.
      - Check occupied destinations before Hydra writes run or sweep metadata, preserving existing files when a run is rejected. LeRobot still permits explicit overwrite and resume.
      - LeRobot supplies task lookup and Hydra output defaults automatically; recipes can omit `run_dir`, `sweep_dir`, and the `hydra` output block. Explicit YAML and command-line overrides retain precedence. The output-default helper is independent of AGX simulation imports.
      - LeRobot's default output paths require a versioned task ID in local dataset metadata (`robot_type`); set `task=<task-id>` explicitly for imported datasets or unavailable metadata. Existing explicit output/model paths remain supported.
  - Breaking change: Remove the unused `agxcave.agxenvs.evaluation` API for standalone benchmarking, metrics collection, and report generation, along with its benchmark example. Existing CLI evaluation, SB3 evaluation callbacks, and video capture remain available and unchanged.
  - Require artificial-terrains >= 0.20.1, which installs Numba for accelerated OpenSimplex terrain generation and no longer advances NumPy's global random state during preset discovery.
  - Development:
    - Document the asset authoring policy: maximize OpenPLX usage, minimize new Python code, and subclass Articulation for robot assets only when absolutely necessary. Require agents to read the policy and discuss exceptions with the person requesting the work before implementation.
    - Document the file-header policy for contributors and coding agents.
    - Require each MR to add a unique branch-based Markdown file under `changes/` instead of editing `releaselog.md` directly; `scripts/update_releaselog.py` merges them at release time.
    - Speed up pytest with parallel workers, better test scheduling, a dummy SDL audio driver in mocked gamepad tests, and fewer redundant test cases.

0.1.26 (2026-10-30):
  - Avoid constructing terrain visuals when AGX has no render context, preventing a bus error during headless resets.
  - Measure evaluation durations with a high-resolution monotonic clock and handle zero elapsed time without dividing by zero. Make SB3 normalization-path tests portable across operating systems.
  - Construct contact materials through `ContactMaterialCfg.class_type(cfg, scene)`; constructors now resolve materials and apply friction models and parameters after scene assets and terrain are available, using the scene's simulation.
    - Expose the initialized AGX handle through the read-only `contact_material` property (previously `cm`). Keep construction dependencies local and parameter application private; `update_parameters()` preserves unspecified AGX values and records settings after successful application.
  - Preserve sensor sampling schedules after delayed buffer refreshes by retaining elapsed-time remainders and skipping missed periods.
  - Avoid a PyArrow import-order crash when starting LeRobot training on Windows.
  - Breaking change: Rename `HeightScanner.scan_heights` to `scan_cached_heights` to clarify its cached grid interpolation behavior.
  - Add shared lazy sensor buffering and configurable `update_period` for cameras, contact sensors, height scanners, and lidar. `Sensor.update(dt, force_recompute=True)` refreshes due buffers immediately; camera rendering and lidar acquisition rates remain controlled by their backends.
  - Breaking change: Custom sensors must implement `_update_buffers_impl()` and use `_update_outdated_buffers()` when exposing readings. Standalone sensor users must call `sensor.update(dt)` after advancing physics; manager-based environments do this automatically.
  - Invalidate sensor readings after reset relaxation. Normalize depth camera output to `(H, W)` and fix depth observations to read from scene sensors. Camera observation errors now propagate instead of silently returning a fixed-size black image; cameras still provide correctly sized zero buffers when no image is available.
  - Fix episode reset ordering: reset events establish physical state before relaxation and stateful reward/cost initialization; episode counters clear before initial observations. Trenching terrain generation now uses the current curriculum difficulty, and locomotion no longer needs a counter-reset event.
  - Align CurriculumManager's API, validation, and lifecycle contract: validate actual manager call arguments and reject unsupported term classes during setup; use named float metrics consistently for logging and display; store class-based term instances directly for reset callbacks. Remove stale environment-index documentation and document and test term registration, metric logging, completed-episode statistics, command resampling, and the initial reset.
    - Breaking change: Curriculum terms return `dict[str, float] | None` and convert tensor values themselves. `modify_reward_weight` now logs `Curriculum/<term>/weight` instead of `Curriculum/<term>`.
  - Breaking change: Older saved locomotion and trenching runs containing removed reset events require manual migration of the `env.yaml` beside the policy checkpoint before playback. These snapshots are not migrated automatically.
    - Locomotion: Replace the `events` block containing `reset_episode_step_count` with `events: null`.
    - Trenching: Remove the entire `events.update_terrain_difficulty` entry and set `curriculums.difficulty.func` to `agxcave.agxtasks.excavator.mdp.curriculums:TrenchingDifficultyCurriculum`. Keep the other events and existing curriculum parameters unchanged.
  - Breaking change: `EventManager.reset()` only resets event-term state and logs/clears event metrics. Use `EventManager.apply("reset")` to execute reset events.
  - Breaking change: Replace the async LeRobot scripts with `agxcave play-async lerobot server` and `agxcave play-async lerobot client`.
  - Fix video capture skipping later episodes in SB3 play and teleoperation by resetting capture timing when simulation time rewinds.
  - Breaking change: Use command line interface `agxcave play lerobot` instead of running `play_lerobot.py`.
  - Add joystick command control for H1 locomotion play, including direct stick/trigger velocity commands, controller lifecycle controls, and orbit-camera control.
  - Clear retained actuator motor lock references during articulation resets, and restore configured zero-speed locking for implicit and mimic controllers.
  - Breaking change: Rename `Affine.map` and `Affine.inv_map` to `map_position` and `inv_map_position`. Use the new `map_velocity` and `inv_map_velocity` methods for velocity conversion.
  - Fix affine joint velocity conversion.
  - Fix command-device playback overriding the configured `SimulationCfg.render_interval` when `--render-interval` is omitted.
  - Fix `agxcave play sb3` failing to restore enum values from saved `env.yaml` configurations.
  - Skip local and inherited property getters when constructing or copying configuration classes.
  - Add RigidBodyCfg.enable_collisions to disable collisions on all body geometries while preserving authored flags by default.
  - Add rigid-body and OpenPLX loader visibility settings to suppress body visuals and center-of-mass axes without changing caller-owned loader configuration.
  - Add SimulationCfg.num_threads to configure AGX's process-wide worker thread count, defaulting to 1. Values must be positive integers.
  - Fix Hydra overrides so serialized enum values are restored to their configured enum types.
  - Add boom-tip position and velocity actions with independent radial, slew, and vertical commands. Slew is commanded directly; translation is solved using the remaining joints, leaving orientation unconstrained.
  - Add the `Forwarder-Grasping-Boom-Tip-Control-v0` task with keyboard and joystick teleoperation and hinge-to-cylinder mappings.
  - Add `constrain_orientation` to task-space position and linear-velocity actions, allowing orientation to remain unconstrained. Defaults preserve previous behavior.
  - Breaking changes:
    - Direct IK method construction now requires an explicit `objective`. Built-in actions supply it automatically.
    - Replace `PositionDifferentialIKMethod` and `VelocityDifferentialIKMethod` with `DifferentialIKMethod`, and their configuration classes with `DifferentialIKMethodCfg`.
  - Update the forwarder model to expose boom and stick hinges for task-space kinematics, couple the grapple jaws, and increase friction in the passive grapple hinges.
  - Suppress known spurious NumPy 2.2.6/Accelerate matrix-multiplication warnings in macOS pytest runs.

0.1.25 (2026-10-09):
  - Add Locomotion task for Unitree H1, including pretrained policy for play.
  - Add optional repeating diffuse textures to rigid terrain and enable the AGX grid texture for H1 locomotion.
  - Fix blank SB3 playback windows after headless training by enabling rendering before creating the environment and viewer camera.
  - Add `--headless` and `--render-interval` to `agxcave play sb3` for evaluation without graphics or with offscreen rendering and video capture. Finalize video capture before closing the environment to avoid a shutdown crash.
  - Update WARA scene to reflect real setup
    - Refactor Schunk EGU-60 gripper asset to more easily swap fingers and add a WARA finger variant
    - Attach WARA wrist camera on mount comprised only of visuals and keep only one fixed camera placed above the table looking down
    - Replace the table and rack with updated models and add screens partially surrounding the scene
    - Swapped model and modified positions of the boxes on the table to match the real scene
  - Migrate OpenPLX articulated-asset signal I/O to `PyControlInterface` and remove legacy signal queues.
  - Add typed `ConfigBase` helpers for copying, replacement, dictionary conversion, and validation. Copies and replacements preserve their concrete subclass type for Pyright.

0.1.24 (2026-10-07):
  - Fix the Unitree G1 body-only and articulated-hand OpenPLX models to initialize their floating pelvis root deterministically.
  - Add configurable viewer camera modes: `auto`, `free`, and interactive `orbit`. Body- and observer-based views default to orbit behavior in `auto` mode, while `free` allows an initially body/observer-relative camera without following it.
  - Add example policies under pretrained, first out is Lift-Cube-Franka-v0, see getting_started.
  - Add reproducible SB3 policy playback from explicit model paths, restoring saved environment, agent, and normalization state alongside pretrained policies.
    - Breaking changes
       - agxcave play command requires {sb3|lerobot} parameter
       - agxcave play sb3 now requires explicit path to trained model instead of timestamp.
  - Fix relative task-space position and pose actions to resolve their target once per policy action and hold it through all inner physics steps. Each new delta references the latest measured pose; it is no longer reapplied during decimation. Absolute position actions also hold the orientation measured at action arrival.
  - Add joint-space command mappings: articulations can now map commanded joints to actuator joints. The Komatsu excavator's hinge-to-cylinder polynomial mapping now uses this mechanism.

0.1.23 (2026-09-30):
  - Updated to use AGX 2.42.3.0 with OpenPLX 0.30.3
    - The Franka Panda visual artifacts are fixed!
    - Breaking changes:
      - Remove `bundle_name` and add `namespace` in all OpenPLX configs.
      - Refer to models and objects using the new namespace.
  - Simulation rendering uses shaders by default, but terrain scenes is not due to terrain visualisation.
  - Fix trenching config and height scanner smoke test to use correct terrain name
  - Breaking changes: Update inverse-kinematics APIs for task-space actions.
    - Replace string values for `TaskSpaceActionCfg.method` with an IK-method configuration object: `PositionIKMethodCfg` for full IK, `PositionDifferentialIKMethodCfg` for position/pose differential IK, or `VelocityDifferentialIKMethodCfg` for velocity differential IK. Differential IK is now the default for position-based task-space control.
    - Update `KinematicChain.compute_IK_b` to accept `target_pose=(rot_target, p_target)` instead of separate `p_target` and `rot_target` arguments.
  - Add task-space velocity control with `TaskSpaceLinearVelocityAction` and `TaskSpaceTwistAction`, backed by differential IK joint-velocity targets.

0.1.22 (2026-09-25):
  - Support hydra for python 3.14 (use dev until hydra comes with official release)
  - Breaking changes: Modify joystick teleoperation API
    - Replace button and axes integers with enums
    - Replaced use of `pygame.joystick` with `pygame._sdl2.controller` for unified device syntax, with `pygame.joystick` used as a fallback, along with a user-specified fallback input mapping.
    - Split analog mapping into thumbstick and trigger mappings. Change some teleoperation configs to use a trigger mapping.
  - Add optional velocity limits on the ImplicitJointController, to prevent joint speeds that exceed the limits permitted by the real machines.
  - Remove lerobot[hilserl] for now - not supported on Windows. May be reintroduced later.
  - Bugfix for --useShaders:
    - Using --useShaders with terrain would make asset colors be grey
  - Debug rendering of soil particles is turned off by default.
  - Use SimulationView-compatible terrain geometry name.

0.1.21 (2026-09-18):
  - Add `PileCfg` and `Pile` for spawning and resetting sampled rigid-body piles, including local-frame pose sampling and optional position bounds.
  - Rename the wood-log-specific `Pile` implementation to `LogPile`; retain the old import as a compatibility alias.
  - Fix AGX test fixtures leaking process-global simulation and application state between tests.
  - Support training on Python 3.14 by disabling lerobot[groot,hilserl] for python 3.14 which is not compatible in latest version 0.6.1

0.1.20 (2026-09-16):
  - Add LeRobot integration for imitation-learning workflows, including replay and updated dataset collection, and synchronous or asynchronous policy inference.
  - Added support for converting offline LeRobot datasets between relative and absolute actions, as well as between joint-space and task-space actions.
  - Filter task-space actions rejected by inverse kinematics during LeRobot collection by default, with an option to retain and annotate them.
  - Add WARA challenge and single-part lift environments.
  - Breaking changes: Update GoFa models to use new URDFs and the Physics3D OpenPLX bundle. Add GoFa 12 model variants. Update the Schunk EGP-C gripper to use the Physics3D OpenPLX bundle and rename its variants.
    - Rename GoFa joints from names such as `joint1` to `joint_1`.
    - Rename existing GoFa OpenPLX variants.
    - Rename `GOFA_SCHUNK_EGPC_THIN_FINGER_PAD_CFG` to `GOFA_5_SCHUNK_EGPC_FINGER2_CFG`.
    - Rename Schunk EGP-C finger models to `SchunkEGPCFinger1` and `SchunkEGPCFinger2`.
  - Add Schunk EGU-60 gripper OpenPLX model.
  - Breaking changes: Replace `KeyboardControlCfg`, `JoystickControlCfg`, and `TeleopDeviceCfg` with `teleoperation` module.
    - Refactor to more extendable structure.
    - Add support for task-space teleoperation (position and pose).
    - Add support for modifiers, currently only boost/slow-motion key/button.
    - Add teleoperation documentation.
  - Breaking changes: Drop Python 3.10-3.11 support.

0.1.19 (2026-09-07):
  - Prevent double episode termination from keyboard press during teleoperation.
  - Allow additional custom bundle paths when loading OpenPLX models.
  - Decouple the `Schunk_EGP_C` grippers from the GoFa bundle and move the model to the new `grippers` directory.
  - Fix teleoperation keyboard/joystick mappings having to be defined in identical order as actions
  - Breaking changes: Refactor OpenPLX loading configuration.
    - Replace `OpenplxCfg` with `OpenPLXLoadCfg` for general OpenPLX assets and `OpenPLXArticulationCfg` for articulated assets.
    - Move `ArticulationCfg.model_name` to `ArticulationCfg.plx_cfg.model_name`.
    - Move `OpenPlxRigidBodyCfg.model_name` to `OpenPlxRigidBodyCfg.plx_cfg.model_name`.
  - Fix memory leak when closing ManagerBasedEnv:s by introducing well-defined close callchain.

0.1.18 (2026-08-24):
  - Updated to AGX 2.42.2.0
    - Updated OpenPLX models to OpenPLX 0.26.7
    - IMPORTANT: Stay on AGX Cave 0.1.17 and AGX 2.42.1.1 for now if you are using the Franka Panda. The Franka Panda has visual artifacts with this AGX version, we expect a patch release soon.
  - Commandline arguments are consistently using hyphens instead of underscore. E.g `--num_episodes` is now `--num-episodes`.

0.1.17 (2026-08-19):
  - Add OpenPLX rigid-body, and WARA assets (see assets/wara_assets).
  - Add Git LFS support.
  - Add ContactSensor reporting signed world-frame net contact forces for configured bodies in ContactSensorCfg.
  - Add support for loading non-AGX skyboxes, i.e. specify directory to load from
  - Add ignored local only directory, for developers' private files

0.1.16 (2026-08-19):
  - Add interactive command control to play
  - Fixed terrain heightfield orientation by writing NumPy height data in Fortran order to match AGX’s indexing convention.
  - Refactored the terrain API around configurable heightfield sources and recipes, including generated and NPZ-backed heightfields.
  - Add Gofa asset with lift task
  - Add support for multiple named kinematic chains on an articulation
  - Add Unitree H1 asset
  - Add Unitree G1 asset
  - Make `HeightScanner` rely on a `heightfield` geometry directly instead of discovering terrain through the scene or terrain wrappers.
  - Fix reset behaviour for `IdealPDJointController`: target init at current joint position with zero velocity and ff effort.
  - Add support for skybox in `SceneDecorator`
  - Add terrain abstraction split between base, deformable, and rigid terrain implementations
  - Compatible with AGX 2.42.1.1

0.1.15 (2026-07-03):
  - Make articulations robot-generic.
    - Use named AGX/OpenPLX materials.
    - Move contact materials closer to tasks/assets.
    - Remove asset-specific articulation/material helpers.
  - ResetRelaxation can be viewed by setting ResetRelaxationCfg.render_relaxation = True.
  - Temporary fix to prevent failing episodes: set fail_on_unstable to false for all excavator tasks that uses terrain to prevent training interruption if relaxation fails.

0.1.14 (2026-07-02):
  - Centralized post-reset relaxation orchestrated by `InteractiveScene`:
    - Per scene relaxation is configured in `ResetRelaxationCfg`.
    - Per asset relaxation is configured `RelaxationCfg` / `RelaxedBodyCfg`.
    - Scene steps the simulation and polls per-asset velocity-based relaxation status until all required participants converge.
    - Articulations opt in by default; rigid bodies and custom assets opt in explicitly.

0.1.13 (2026-07-02):
  - Refactored articulated-asset initialization and reset to centralize shared logic in `Articulation`.
  - Simplified robot assets such as Franka by removing duplicated asset-specific setup.
  - Improved controller reset handling after initial joint pose setup.
  - Add a task-space actions using kinematic-chain IK, with base-frame and relative commands.
    - Position action
    - Pose action
  - Compatible with AGX 2.42.1.0

0.1.12 (2026-06-25):
  - Fix bug in tutorial
  - Add check for existing UniformPositionCommandCfg.frame_name

0.1.11 (2026-06-23):
  - Uses AGX 2.42.0.2:
    - Excavator uses the new reduced-DOF track model and AGX 2.42 `Vehicles.TrackSystem` OpenPLX definitions.
    - Still using the "old" OpenPLX signal interface, will use the new one in a later release.
  - Added configurable action bounds:
    - `ActionTermCfg.action_bounds` accepts a single `(low, high)` pair or a dictionary keyed by action/joint/command name.
    - Joint, binary-joint, and vehicle actions expose action names for per-action bounds.
    - Franka lift and the robotic-arm tutorial now show how policy action bounds relate to `scale`, `offset`, and `clip`.
  - Fix: reset hinge angles consistently by clearing both winding number and last angle before refreshing the attachment pair transform.
  - Improved configuration and reproducibility support:
    - `from_dict` now supports nested config updates and mapping-valued union fields such as per-action bounds while preserving validation.
    - `ManagerBasedEnv.seed` now seeds Python's `random` module in addition to NumPy and PyTorch.

0.1.10 (2026-06-11):
  - Refactored OpenPLX model selection for articulated assets:
    - `ArticulationCfg.plx_model_name` was renamed to `model_name`.
    - `OpenplxCfg.model_path` is now required and points to the OpenPLX file that contains the selectable models.
    - Franka, excavator, and forwarder assets now load the configured `model_name` through OpenPLX optional parameters.
  - Added reusable articulation kinematic chains, see `KinematicChainCfg` and `KinematicChain`.
  - Improved reset/event behavior:
    - `reset_joints_from_range` and `reset_joints_to_ground_pose` no longer recache articulation body transforms during reset, thereby removing relaxation drag.
    - Articulation body-transform caching is now private and restricted to initialization to avoid changing the reset baseline.
  - Improved realtime and remote-viewing workflows:
    - `agxcave random-agent` and `agxcave play` now support `--realtime 0|1`.
    - `agxcave random-agent` and `agxcave play` now support `--rcs`, which enables the AGX remote command server and default port range.
  - Improved controller behavior -  `ImplicitJointControllerCfg` now supports `locked_at_zero_speed`.
  - Restored and extended rigid body texture support:
    - `RigidBodyCfg` now supports `texture_file`, `texture_scale`, and `texture_repeat`.
    - The excavator asset texture and AGX texture search path handling were updated.
  - Fix: SB3 observation normalization now defaults to the agent config value, with the vector-env fallback changed to `False`.
  - Added `pyright` as a developer dependency and cleaned up type annotations around `MISSING`.

0.1.9 (2026-05-26):
  - Added a Franka Panda cube-lift task, registered as `agxcave/Lift-Cube-Franka-v0`:
    - Panda asset
    - `JointPositionAction`
    - `BinaryJointAction`
    - Refactor `UniformPositionCommand`
    - Reusable robot-style observations, rewards, terminations
    - (untuned) SB3/SafeRL PPO configs
  - Configurable `friction_model` for contact materials (crucial for grasping)
  - Fix: Apply material to rigid body assets
  - Added the `create-agxcave-project` CLI wizard for generating standalone AGX Cave task projects, including package scaffolding, Gymnasium task registration, environment config templates, and optional SB3 PPO config.
  - Added a robotic arm tutorial that walks through project setup, scene/action/command/observation/reward/termination/curriculum config, training, and play.
  - Improved headless workflows:
    - `SimulationCfg.render_mode` was removed; use `SimulationCfg.render_interval = 0` to disable rendering and avoid creating a graphics context.
    - `agxcave train` and `agxcave random-agent` now support `--render-interval`.
    - Viewer and track visuals are skipped when no graphics context is available, and the init/close smoke test runs without rendering.
  - Import `pygame` only when joystick/gamepad support is used
  - filter known NumPy 2.2.x warnings in pytest on macOS, and fix small CLI/doc typos.
  - Added generic code-agent instructions in `AGENTS.md` and `CLAUDE.md`.
  - Reward terms are logged by default when using the `train` CLI command.
  - The `agxcave train` command now supports the following parameters in `sb3_ppo_cfg.yaml`: `target_kl`, `clip_range_vf`, `use_sde` and `policy_kwargs`.
    - **Note**: `policy_kwargs` must follow the dictionary style, (string is not supported). Also right now only functions in the `torch.nn` module can be used in `policy_kwargs`. For example:
      ```yaml
        policy_kwargs:
          activation_fn: nn.ELU
          net_arch:
            pi: [256, 128, 64]
            vf: [256, 128, 64]
      ```

0.1.8 (2026-05-11):
  - tasks now uses namespace `agxcave` instead of prefix "AgxCave-" to make it easier to find all agxcave tasks. This means:
    - **You have to rename your external tasks**:
    - All agxcave task id:s should be defined using `agxcave.agxtasks.registry.agxcave_task_id()`, see [__init__.py](agxcave/agxtasks/excavator/__init__.py) for examples, e.g.
      ```python
        import gymnasium as gym
        from agxcave.agxtasks.registry import agxcave_task_id
        gym.register(
          id=agxcave_task_id("Rock-Capturing", version=0),
          ...
      ```
    - You must use the namespace syntax when referring to tasks, See [Getting started](docs/getting_started.md) for info, e.g.
      ```bash
      uv run agxcave random-agent agxcave/Rock-Capturing-v0 --num_episodes 3
      ```
  - linting and formatting is now done with ruff, see [Developer Guidelines](docs/developer_guidelines.md) for info
  - Support for using uv - the much faster pip alternative. See [Getting started](docs/getting_started.md) for info.

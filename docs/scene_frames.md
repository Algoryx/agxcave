# Configured scene frames

Declare independent world-space coordinate frames as ordinary scene entities:

```python
from agxcave.agxenvs.scene import FrameCfg, InteractiveSceneCfg
from agxcave.agxenvs.utils.configclass import configclass

@configclass
class SceneCfg(InteractiveSceneCfg):
    target = FrameCfg(pos=(0.2, 4.0, 2.0), debug_vis=True)
    inspection = FrameCfg(pos=(1.0, 0.0, 2.0), rot=(0.0, 0.0, 1.0, 0.0))
```

`pos` is in metres; `rot` is a unit quaternion in AGX `(x, y, z, w)` order.
Frames have no parent body or transform graph. `visual_scale` controls axes size
(default 0.8). Visualization is optional and does not affect frame state.
The scene field name becomes the native observer name and the registry key.
Use distinct native names from observer frames authored in robot models.

`scene.frames` is a read-only `Mapping[str, Frame]`; its frame objects are mutable:

```python
target = env.scene.frames["target"]
target.set_position((0.5, 4.0, 2.5))  # retains orientation
position = target.get_position()  # agx.Vec3
pose = target.get_pose()  # (agx.Quat, agx.Vec3)
target.set_pose(pose)
observer = target.observer_frame  # native AGX pose/transform APIs
target.set_debug_vis(False)
```

`get_pose()` and `set_pose()` use `agx_math.AgxPose`: `(rotation, position)` in
world coordinates, with `agx.Quat` and `agx.Vec3` respectively.

Use `SceneEntityCfg(name="target")` for manager term references. Frames are built
in the existing CREATE phase, before contact materials, sensors and managers.
Within CREATE, declaration order applies; an entity constructor needing a frame
must declare it earlier. Setting an inherited frame config to `None` disables it.
An ordinary scene with no FrameCfg fields has an empty frame registry.

`scene.reset()` restores configured frame poses after assets and before sensor
buffers. Reset events run afterward, so sampled poses survive the reset.
`sample_reach_target_pos` accepts `frame_cfg=SceneEntityCfg(name="target")` and
changes only that frame's position. A missing frame raises an error. Rewards and
terminations should read the live runtime frame, rather than its initial config.
Rock capturing uses `target` for both stone consumers, retaining their existing
XYZ reward distance and YZ termination distance.

Frames live for the lifetime of their simulation. Scene close hides their axes;
`SimulationContext.close()` removes native observer frames through
`Simulation.cleanup(CLEANUP_ALL)`. There is no independent `Frame.close()` or
closed-frame state; do not use frames after their simulation has shut down.
Command tensors remain owned by command terms. Position commands use private
Frame markers outside the scene registry. Debug visibility can be toggled without
altering commands. Environment teardown hides command markers through the
existing visibility API, then simulation cleanup removes their native observers.

## Migration from scene target_position (issue 133)

This is an explicit configuration/API migration. Old keys are rejected by the
normal config loader. Make a copy of saved `env.yaml` files before updating them.
The same edits apply to external Hydra YAML and direct `from_dict()` input.

- Delete `scene.target_position: null` from scenes without a target.
- Replace a non-null Python `target_position = (x, y, z)` declaration with
  `target = FrameCfg(pos=(x, y, z), debug_vis=True)`.
- For saved YAML, replace the old key with the following mapping, retaining the
  saved position. The task's Python scene config must declare the same `target`
  FrameCfg field; the loader updates declared entities and does not instantiate
  new scene fields from YAML.

```yaml
scene:
  target:
    class_type: agxcave.agxenvs.scene.frame:Frame
    pos: [0.2, 4.0, 2.0]
    rot: [0.0, 0.0, 0.0, 1.0]
    debug_vis: true
    visual_scale: 0.8
```

Rock-capturing Easy and Vision variants inherit the migrated target declaration.
The previous singleton methods `get_target_frame()` and
`get_or_create_target_frame()` and `scene.target_frame` are removed. Replace them
with `scene.frames["target"]` (or `.observer_frame` for native APIs).
For reset sampling, replace `target_attr` with `frame_cfg`, declare that frame,
and replace reads of `env.reach_target_pos` with the frame's live position.
An event no longer creates a frame or writes an environment target attribute.
Custom stone consumer terms can select another frame with `target_cfg`.

Hydra overrides use `env.scene.target.pos=[0.2,4.0,2.0]` and
`env.scene.target.debug_vis=false`. SB3 playback restores the migrated `env.yaml`
and then applies explicit playback overrides as before.

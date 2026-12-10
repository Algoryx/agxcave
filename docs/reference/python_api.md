# Python API entry points

Start with these configuration/runtime owners when writing tasks or extending
the framework. The linked source defines the complete signatures and defaults;
these entry points complement the behavioral reference pages.

| Interface | Responsibility | Further reading |
| --- | --- | --- |
| `ManagerBasedEnv` / `ManagerBasedEnvCfg` | Environment construction, stepping, reset and playback configuration | [Architecture](../concepts/architecture.md), [reset](reset.md), [playback](playback_settings.md) |
| `ConfigBase` / `configclass` | Typed configuration copying, serialization and validation | [Configuration model](../concepts/configuration.md) |
| `InteractiveScene` / `InteractiveSceneCfg` | Assemble configured assets, terrain, sensors and frames | [Scene frames](scene_frames.md), [reset ownership](reset.md#how-assets-are-handled) |
| `AssetBase` | Shared asset lifecycle contract | [Teardown](teardown.md), [asset authoring](../development/developer_guidelines.md#asset-authoring) |
| `ManagerBase` | Shared manager/term infrastructure | [Architecture](../concepts/architecture.md#tasks-scenes-and-assets) |

## Sources

- [Environment](https://git.algoryx.se/algoryx/external/xscave/agxcave/-/blob/main/agxcave/agxenvs/manager_based_env.py)
  and [environment configuration](https://git.algoryx.se/algoryx/external/xscave/agxcave/-/blob/main/agxcave/agxenvs/manager_based_env_cfg.py).
- [Configuration helpers](https://git.algoryx.se/algoryx/external/xscave/agxcave/-/blob/main/agxcave/agxenvs/utils/configclass.py).
- [Scene](https://git.algoryx.se/algoryx/external/xscave/agxcave/-/blob/main/agxcave/agxenvs/scene/interactive_scene.py)
  and [scene configuration](https://git.algoryx.se/algoryx/external/xscave/agxcave/-/blob/main/agxcave/agxenvs/scene/interactive_scene_cfg.py).
- [Asset base](https://git.algoryx.se/algoryx/external/xscave/agxcave/-/blob/main/agxcave/agxenvs/assets/asset_base.py).
- [Manager base](https://git.algoryx.se/algoryx/external/xscave/agxcave/-/blob/main/agxcave/agxenvs/managers/manager_base.py).

Source links target development `main` and require repository access. Check your
installed release's source when exact version matching matters. Use the
[task-building tutorial](../tutorials/robotic_arm.md) for a complete example;
[configuration overrides](../guides/configuration.md) cover changes without code.

[All reference](../README.md#reference)

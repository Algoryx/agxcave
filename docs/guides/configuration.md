# Customize a task configuration

Use overrides to run an experiment without editing task defaults. First install
AGXCave using [Getting started](getting_started.md). For config-class ownership,
inheritance, and validation, see [The configuration model](../concepts/configuration.md).

## Hydra configuration selection and overrides

SB3 `train` and `play` support Hydra config selection. The paths below illustrate
a configuration file in your own project; create it before running the command:

```bash
uv run agxcave train \
  agxcave/Rock-Capturing-v0 \
  --hydra-config conf/sweeps/rock_capture
```

or equivalently:

```bash
uv run agxcave train \
  agxcave/Rock-Capturing-v0 \
  --hydra-config-path conf/sweeps \
  --hydra-config-name rock_capture
```

For a model directory containing `env.yaml`, that saved environment configuration takes precedence over selected Hydra
configuration values. Explicit `--hydra-override` values are applied afterwards, so they can safely modify a saved
run for playback:

```bash
uv run agxcave play sb3 \
  agxcave/Rock-Capturing-v0 \
  agxcave_outputs/sb3/Rock-Capturing-v0/rock_capturing_easy_sb3/<run>/final_model.zip \
  --hydra-override env.sim.render_interval=4
```

Repeat `--hydra-override` for multiple values. Playback overrides must use the `env.` or `agent.` namespace; for
example, `--hydra-override agent.normalize_obs=false`. Hydra's own `hydra.*` overrides are also forwarded normally.

Available Hydra-related options:

- `--hydra-config`: Config path or name.
- `--hydra-config-path`: Config directory.
- `--hydra-config-name`: Config file name.
- `--hydra-multirun`: Enable Hydra multirun mode for training.
- `--hydra-override KEY=VALUE`: Apply a Hydra override; repeat for multiple values.

## Configure defaults in task code

For a lasting task variant, copy or specialize its configuration in Python and
register a distinct task ID. Follow the [robotic arm tutorial](../tutorials/robotic_arm.md).
Keep configuration behavior in its runtime owner, and validate the final config
when it is consumed. Use a task's `play_mode()` to select playback defaults;
see [playback profiles](../reference/playback_settings.md) for precedence and scope.

LeRobot training recipes use positional Hydra overrides rather than the main CLI
wrapper flags. See [LeRobot configuration](lerobot_ecosystem.md#configuration-shape).

[All documentation](../index.md)

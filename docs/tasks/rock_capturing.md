# Excavator rock capturing

Use an excavator bucket to manipulate a rock on deformable terrain. This example
combines articulated heavy machinery, frictional contact and terrain interaction.

| Property | Value |
| --- | --- |
| Task ID | `agxcave/Rock-Capturing-v0` |
| Scene | Komatsu excavator, rock mesh, and deformable terrain |
| Requirements | Compatible licensed AGX with terrain support and the configured asset resources; fetch LFS assets for the checkout |
| Actions | Boom, arm, bucket curl, rotation and tilt velocity commands |
| Observations | Joint state/forces, rock and bucket state, cabin pitch, and previous action |
| Learning | Registered SB3 PPO and SAC configs; shaped rewards |
| Episode end | Configured bucket-depth/rock-distance limits or 600-step timeout |
| Pretrained policy | None bundled for this task |

## Inspect the environment

```bash
uv run agxcave random-agent agxcave/Rock-Capturing-v0 --num-episodes 1
```

Expect an excavator, rock and terrain scene. Random actions exercise the controls;
they are not a capture policy. To train, follow the [SB3 guide](../guides/stable_baselines3.md).
The configured rewards guide rock capture; there is no dedicated success termination.

See the [task configuration](https://git.algoryx.se/algoryx/external/xscave/agxcave/-/blob/main/agxcave/agxtasks/excavator/rock_capturing/config/rock_capturing_cfg.py)
for observation terms, reward definitions and failure thresholds, and the
[terrain guide](../guides/terrains.md) for terrain customization.

[Task catalogue](index.md)

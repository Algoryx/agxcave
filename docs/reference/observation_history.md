# Observation history

Controllers can receive recent observations by configuring individual terms:

```python
from agxcave.agxenvs.managers import ObservationGroupCfg, ObservationTermCfg
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.mdp.observations import robot_joint_positions
from agxcave.agxenvs.utils.configclass import configclass

@configclass
class PolicyObservations(ObservationGroupCfg):
    position: ObservationTermCfg = ObservationTermCfg(
        func=robot_joint_positions,
        params={"asset_cfg": SceneEntityCfg(name="robot")},
        num_steps=6,
        flatten_history=True,
    )
```

`num_steps` is a sample count including the current observation. Its default of
`1` preserves the term's original shape. The group also controls
`concatenate_terms` and `enable_corruption` as usual.

For action-driven environment steps, observations are sampled once after the
decimated physics steps and sensor updates. With a 0.02 s control interval, six
samples span 0.1 s from oldest to current after startup. Changing the timestep
does not automatically change `num_steps`.

## Group overrides

Set `num_steps` or `flatten_history` on a group to override that setting on every
active term, including terms with an explicit value:

```python
@configclass
class PolicyObservations(ObservationGroupCfg):
    num_steps: int | None = 4
    flatten_history: bool | None = False
    position: ObservationTermCfg = ObservationTermCfg(
        func=robot_joint_positions,
        params={"asset_cfg": SceneEntityCfg(name="robot")},
        num_steps=2,  # The group overrides this with 4.
    )
```

The settings override independently. Both default to `None`, which preserves
each term's setting. For example, setting only the group length preserves each
term's flattening choice. `flatten_history=False` explicitly selects stacked
history; `num_steps=1` selects only the current observation. Resolved lengths
below one are rejected.

Overrides apply to the manager's copied term configurations. The caller's
configuration remains unchanged. Each term still owns its history, and group
concatenation retains its existing order; no history is stacked after concatenation.

## Output layout

Samples are ordered oldest to newest. For a term returning `(1, D)`:

| Configuration | Output shape |
| --- | --- |
| `num_steps=1` | `(1, D)`, regardless of `flatten_history` |
| `num_steps=H`, `flatten_history=True` | `(1, H * D)` |
| `num_steps=H`, `flatten_history=False` | `(1, H, D)` |

For example, two samples `[1, 2]` and `[3, 4]` become `[1, 2, 3, 4]` when
flattened. Higher-dimensional features retain their axes when stacked:
`(1, *features)` becomes `(1, H, *features)`.

Concatenation remains along the last dimension, with each term's history kept
together. All other dimensions must match; incompatible layouts are rejected
when preparing the manager. Use `concatenate_terms=False` for separate terms or
different history lengths with stacked outputs. Gymnasium spaces reflect the
resulting shapes. Both concatenated and dictionary term spaces omit the leading
singleton batch axis and describe one sample.

## Image observations

Keep camera terms in a non-concatenated group so each camera remains separate.
For example, with a sensor named `camera`:

```python
from agxcave.agxenvs.managers import ObservationGroupCfg, ObservationTermCfg
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.mdp.observations import camera_rgb
from agxcave.agxenvs.utils.configclass import configclass

@configclass
class ImageObservations(ObservationGroupCfg):
    rgb: ObservationTermCfg = ObservationTermCfg(
        func=camera_rgb,
        params={"camera_cfg": SceneEntityCfg(name="camera"), "output_name": "color_output"},
        clip=(0.0, 1.0),
        num_steps=3,
        flatten_history=False,
    )

    def __post_init__(self):
        self.concatenate_terms = False
```

Built-in camera observations include a batch dimension: RGB returns
`(1, 3, H, W)` and depth returns `(1, 1, H, W)`. With `T` history steps,
`flatten_history=False` returns `(1, T, C, H, W)`, ordered oldest to newest.
With `flatten_history=True`, it returns a vector `(1, T * C * H * W)`.
On reset, the first image is repeated to fill the history.

The manager does not merge the history and channel dimensions. See
[Policy inputs and data collection](#policy-inputs-and-data-collection) for how consumers
handle image history.

## Initialization, reset, and sampling

Every term has a bounded `ObservationHistory` backed by `collections.deque`,
including terms with `num_steps=1`. Samples are detached copies of observations
after normal processing, including noise when enabled.

Initialization fills the buffer by repeating the first processed observation.
Episode reset resets stateful terms, clears old-episode samples, and fills the
buffer with the new first observation. Startup repetitions are padding. The
environment returns this initialized result without appending the sample again.

`ObservationManager.compute()` evaluates terms and appends one sample each time
it is called. There is no timestamp tracking or duplicate-call suppression.
Use `observation_manager.observations` to read the latest result without advancing
history. HUD logging also reads cached current observations.

The existing `env.step(None)` idle path advances one physics step and returns
cached observations. LeRobot collection computes observations once after this
idle path; it reuses the environment's observations when an action or teleoperation
already triggered normal computation. Its separate SB3 policy manager resets at
episode start, uses that initial sample for the first action, and computes once
for each subsequent action request.

Custom callers must follow the same lifecycle: reset after scene/sensor reset,
compute once for each desired observation update, and use cached reads otherwise.
There are no runtime checks for changing tensor shape, dtype, or device; terms
must keep their configured output contract.

## Policy inputs and data collection

Support for observation history depends on the policy wrapper or dataset collector:

| Consumer | Vector history | Image history | Note |
| --- | --- | --- | --- |
| SB3 | Supported; the wrapper flattens stacked vectors. | Not supported by image policies. | `MultiInputPolicy` flattens image history without passing it through a CNN, even when `flatten_history=False`. |
| SafeRL | Supported; the wrapper flattens stacked tensors. | No image-specific policy support. | Image tensors are flattened; non-concatenated groups are unsupported. |
| LeRobot collection | Requires `flatten_history=True` and `concatenate_terms=True`. | History is unsupported; single images with `num_steps=1` are supported. | Set `num_steps=1` for state and image terms, then use `delta_timestamps` to assemble temporal inputs when loading the dataset. |


History settings are saved in the environment configuration. Use the same
settings for training and playback: changing them changes the input shape
expected by a checkpoint.

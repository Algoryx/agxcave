# Observation history

Observation history supplies recent measurements to a controller as part of its
normal observation input. The task author chooses the window before training.
The controller does not request a different window at each action. History is
disabled by default, preserving existing task and policy inputs.

Current observations can already contain motion information such as velocities.
History adds a sequence that can expose trends or information missing from one
measurement. It is optional and does not guarantee better learning. PPO's training
rollout stores experience for updating weights; it does not automatically give a
feed-forward controller recent measurements as input when choosing an action.

## Configure a duration in seconds

```python
from agxcave.agxenvs.managers import ObservationGroupCfg, ObservationTermCfg
from agxcave.agxenvs.mdp import observations as mdp
from agxcave.agxenvs.utils.configclass import configclass


@configclass
class PolicyCfg(ObservationGroupCfg):
    base_velocity = ObservationTermCfg(func=mdp.base_lin_vel)
    gravity = ObservationTermCfg(func=mdp.projected_gravity)

    history_duration = 0.1
    flatten_history_dim = True
```

Set this group as the task's `observations.policy`. A group's non-`None`
`history_duration` overrides every term's duration and flatten setting. `None`
(the group default) retains each term's settings. Group duration `0.0` explicitly
disables all its history. There is one buffer per term, without double stacking.

For selected signals only, leave the group's duration at `None` and set
`ObservationTermCfg(history_duration=0.1, ...)` on those terms. Other terms retain
their current-only output. A term's default duration is `0.0`.

The normal observation interval is `step_dt = sim.dt * decimation`. The requested
duration is a **minimum oldest-to-current span**, including the current sample:

```text
sample count = ceil(history_duration / step_dt) + 1
```

Floating-point ratios very close to a positive integer use that integer. With
regular sampling after warm-up:

| Requested window | Control interval | Samples, including current | Timestamp span |
| --- | --- | --- | --- |
| 0.10 s | 0.02 s | 6 | 0.10 s |
| 0.10 s | 0.03 s | 5 | 0.12 s |
| 0.01 s | 0.02 s | 2 | 0.02 s |

Durations round up, so a non-divisible request can cover more time. There is no
interpolation. Negative or non-finite durations are errors; zero disables history.
Enabled history requires a finite positive control interval. Construct a new
manager/environment when changing the control interval or observation contract.
`observation_manager.group_obs_history_length` reports resolved counts per group
and term (zero for disabled terms).

## Sampling and reads

`ManagerBasedEnv` records the settled initial observation after reset and a new
sample after each normal control step. Physics substeps, rendering, and wall time
do not independently add samples. A history sample is the output after the term's
configured noise; reading history does not resample that noise.

```python
# Inspect current stored history, without advancing it.
observations = env.observation_manager.compute()

# A controller that advances physics outside the normal action-step path can
# explicitly request a sample. The manager checks actual simulation time.
observations = env.observation_manager.compute(update_history=True)
```

Updates are accepted only when at least `step_dt` has elapsed since the previous
recorded sample, with tolerance for floating-point timestep accumulation. Repeated
or early queries return existing history. Such output includes the latest
**recorded** observation, which can be older than the queried physical state when
the controller queries faster than the configured interval. Current-only terms
continue recomputing normally.

`step(action=None)` advances one physics step and returns the environment's cached
observations. Direct LeRobot collector and policy-wrapper consumers explicitly
request history updates, subject to the same time gate. Custom consumers should
do likewise when they need sampling outside normal action steps.

Policy-controlled dataset collection uses a separate observation manager for the
SB3 controller. Its action callback exposes `reset()` and the collection entry
points pass that method as `LeRobotCollector(policy_reset=...)`, clearing the
policy's history after each environment reset. Custom stateful policy callbacks
should supply the same explicit per-episode reset callback.

If a consumer skips sampling events, the manager appends only the next actual
measurement; it cannot reconstruct the missed measurements. The fixed number of
retained samples then covers a longer span. Configure and call the controller at
regular control intervals when it requires uniform time spacing.

Construction probes and reads before the first recording do not enter stored
history. Logging/HUD reads do not advance it. Rewinding simulation time requires a
manager reset before recording again.

## Layout and controller compatibility

History-enabled terms must return tensors shaped `(1, *features)`, with at least
one feature axis. Use `(1, 1)` for a scalar. The leading singleton is retained to
match the existing vector observation convention. Existing unbatched camera terms
need an explicit leading singleton before enabling history; do not infer whether
a singleton channel axis is a batch axis. History-disabled shapes are unchanged.

For a term returning `(1, D)` and H retained samples:

- `flatten_history_dim=True` (default) returns `(1, H * D)`.
- `flatten_history_dim=False` returns `(1, H, D)`.

The time dimension runs **oldest to newest**, with the current recorded sample
last. Each term is independently flattened before group concatenation. For scalar
terms A and B with three samples the flat output is:

```text
[A_old, A_middle, A_current, B_old, B_middle, B_current]
```

With matching lengths and unflattened terms, concatenation on the last feature
axis retains a time-by-features layout. Incompatible concatenated shapes raise an
error during manager construction. `concatenate_terms=False` preserves a dictionary
of term tensors and supports different history lengths or feature shapes.

History data is detached from autograd, retains the sample dtype/device, and owns
its storage. Returned tensors do not alias the bounded ring storage. Terms must
retain their construction-time shape, dtype and device; changing these requires
constructing a new manager. Dictionary spaces retain the leading singleton as
they did without history; concatenated
spaces exclude it. SB3 and SafeRL wrappers flatten tensor policy input to match
their declared policy spaces. Dictionary policies require a compatible consumer.

LeRobot's dataset feature conversion supports flattened, concatenated history.
It explicitly rejects stacked or dictionary/image history instead of encoding it
as ordinary camera frames. The observation manager can retain image-shaped terms
with the required leading singleton, but that does not add historical-image
encoding to every learning backend. LeRobot policies can also have their own
temporal input mechanisms; avoid accidental double history.

Enabling history changes controller input size and meaning. Train a compatible
policy, and preserve duration, control interval, term order, flattening, noise,
and reset settings at playback. Existing checkpoints trained with current-only
observations cannot simply receive expanded inputs. History settings use normal
configuration serialization and saved `env.yaml` restoration.

## Reset and warm-up

Reset clears all old-episode samples and resets stateful observation terms. The
first recorded observation is repeated into every missing slot to provide a
fixed input shape immediately. These repeated entries are padding, not real
measurements of pre-episode motion. As new samples arrive, they replace the padded
entries; the requested measured span becomes available after warm-up.

History does not cross episode boundaries. Reset may teleport the robot or
randomize the scene, so concatenating the previous episode would describe motion
that did not occur continuously. Cross-episode recording is a separate dataset or
logging concern.

# Specification: Scene-Owned Reset Relaxation

## Goal

Move all reset-time simulation stepping to a single scene-owned method:
`InteractiveScene.post_reset_relaxation()`.

After this change, `scene.reset()` restores canonical state only, reset events
apply per-episode initialization only, and the scene owns every AGX step used to
settle the reset state before the first observation.

## Pre-Migration State

Reset-time relaxation was hidden in several places before this migration:

- `KomatsuExcavator.reset()` restores the cached articulation baseline, locks
  actuators at zero speed, calls `sim.stepForward()` 60 times, and unlocks
  actuators.
- `Forwarder895.reset()` restores the cached articulation baseline, locks
  actuators at zero speed, calls `sim.stepForward()` 5 times, and unlocks
  actuators.
- `agxcave.agxenvs.mdp.events.relax_system()` can be configured as a reset
  event. It sets the simulation timestamp to zero, calls `sim.stepTo(t)`, and
  sets the timestamp back to zero.

This makes reset ordering ambiguous. `ManagerBasedEnv.reset()` currently calls
`scene.reset()` before `EventManager.reset()`. That ordering is only correct if
`scene.reset()` does not step, because event reset terms are the phase that
applies random root poses, random joint poses, terrain randomization, material
randomization, and target sampling for the new episode.

## Target Reset Phases

### 1. Restore Phase

`scene.reset()` restores canonical state only.

Requirements:

- Terrain restores terrain-owned state.
- Each asset restores a fixed, known-good baseline snapshot.
- Asset controllers and sensors clear their reset-time state.
- No simulation stepping is allowed.
- Asset reset must not refresh the baseline snapshot.

### 2. Episode Initialization Phase

`EventManager.reset()` applies per-episode changes.

Examples:

- random joint positions;
- random root poses;
- terrain randomization;
- material randomization;
- target sampling.

Requirements:

- Event changes are episodic and must not become the next reset baseline.
- Events must not step the simulation.
- `relax_system` must not be used as a reset event after this migration.

### 3. Relaxation Phase

`scene.post_reset_relaxation()` owns reset-time stepping.

Requirements:

- The scene asks assets to prepare for relaxation before stepping.
- Asset preparation may lock motors at zero speed, send neutral targets, clear
  temporary forces, or clear transient controller/actuator state.
- Asset preparation must not step the simulation.
- The scene sets the simulation timestamp to `0.0` before relaxation stepping.
- The scene steps the simulation and asks participating assets whether they are
  relaxed after each step.
- The scene accepts the reset only when all required participants report relaxed
  for the configured number of consecutive stable steps.
- Fixed step counts are safety budgets and compatibility fallbacks, not the
  primary definition of relaxed.
- The scene asks assets to finalize relaxation after stepping.
- Asset finalization may unlock motors or restore runtime actuator settings.
- Asset finalization must run even if stepping fails, so temporary locks are not
  left enabled.
- The scene restores the simulation timestamp to `0.0` before reset returns.

## Target Environment Reset Order

The required relative order is:

```python
self.scene.reset()
self.event_manager.reset()
self.scene.post_reset_relaxation()
# compute observations, rewards, costs, and termination state
```

Other manager reset calls may remain around this sequence if they only clear
bookkeeping. Any manager reset or compute operation that depends on settled AGX
state must happen after `scene.post_reset_relaxation()`.

Curriculum state needed by reset events may still be computed before
`EventManager.reset()`, as long as it does not step or mutate reset baselines.

## Scene API

Add a method on `InteractiveScene`:

```python
def post_reset_relaxation(self) -> ResetRelaxationResult:
    ...
```

The method:

1. Collects relaxation participants from scene assets (all assets with `relaxation.enabled=True`).
2. Calls `prepare_reset_relaxation()` on each participant.
3. Determines the maximum step budget.
4. Steps the simulation centrally with `self.sim.stepForward()`.
5. Collects relaxation status from participating assets after each step.
6. Stops after all required participants have reported relaxed for the required
   number of consecutive stable steps.
7. Calls `finalize_reset_relaxation()` on each participant.
8. Returns a small result object for logging and tests.

Suggested status and result shape:

```python
@dataclass
class ResetRelaxationStatus:
    relaxed: bool
    name: str
    reason: str | None = None
    metrics: dict[str, float] | None = None


@dataclass
class ResetRelaxationResult:
    steps: int
    stable: bool
    statuses: tuple[ResetRelaxationStatus, ...] = ()
    reason: str | None = None
```

The scene owns the aggregate decision. Assets only report their own state.

## Configuration

Add reset relaxation configuration to `InteractiveSceneCfg`, and add a reusable
`RelaxationCfg` that assets can embed in their configs.

Suggested shape:

```python
@configclass
class ResetRelaxationCfg:
    enabled: bool = True
    max_steps: int = 120
    stable_steps: int = 3
    fail_on_unstable: bool = True

    def __post_init__(self):
        # max_steps >= 0, stable_steps >= 1, log_every_n_steps >= 0 enforced here


@configclass
class RelaxedBodyCfg:
    body: str
    max_linear_velocity: float = 0.05
    max_angular_velocity: float = 0.05


@configclass
class RelaxationCfg:
    enabled: bool = True
    bodies: tuple[RelaxedBodyCfg, ...] = ()
    required: bool = True


DISABLED_RELAXATION_CFG = RelaxationCfg(enabled=False)


@configclass
class AssetBaseCfg:
    relaxation: RelaxationCfg = DISABLED_RELAXATION_CFG


@configclass
class ArticulationCfg(AssetBaseCfg):
    relaxation: RelaxationCfg = RelaxationCfg()  # all articulations opt in by default
```

Semantics:

- `enabled=False` skips reset relaxation entirely.
- `max_steps` is the safety budget for the scene-owned relaxation loop.
- `stable_steps` is the number of consecutive aggregate-relaxed steps required
  before the scene accepts the reset.
- `fail_on_unstable=True` raises if `max_steps` is reached without convergence.
- `RelaxationCfg.enabled=False` opts an asset out of status-based relaxation.
- `RelaxationCfg.required=False` lets an asset report diagnostics without blocking
  aggregate relaxation.
- `RelaxedBodyCfg.body` names a body the asset can resolve, for example a body
  inside an articulation assembly.
- For articulations, empty `RelaxationCfg.bodies` means the asset evaluates
  `reference_body_name`.
- `max_linear_velocity` and `max_angular_velocity` are per-body velocity
  thresholds.

`RelaxationCfg` is intentionally asset-local. The scene should not know how to
resolve body names for every asset type. It should ask the asset for status and
aggregate the answers.

For backward compatibility, vehicle assets can initially set scene
`max_steps` high enough to cover current behavior:

- `KomatsuExcavator`: current fixed behavior is 60 steps.
- `Forwarder895`: current fixed behavior is 5 steps.

Those numbers should not be treated as the definition of relaxed once body
velocity criteria are available.

## Asset Hook API

`AssetBase` owns the reset relaxation hook contract because `AssetBaseCfg` owns
`RelaxationCfg`. `prepare_reset_relaxation()` and `finalize_reset_relaxation()`
are no-ops in the base. `reset_relaxation_status()` raises `NotImplementedError`
in the base; any asset with `relaxation.enabled=True` must override it or inherit
a concrete implementation. `AssetBase` also provides a protected helper
`_velocity_relaxation_status(default_body_name, body_getter)` that implements the
common velocity-check pattern; `RigidBody` and `Articulation` both delegate to it.

Required base contract:

```python
class AssetBase:
    def prepare_reset_relaxation(self) -> None:
        pass  # no-op; override to lock motors, clear forces, etc.

    def reset_relaxation_status(self) -> ResetRelaxationStatus:
        raise NotImplementedError  # must override when relaxation.enabled=True

    def finalize_reset_relaxation(self) -> None:
        pass  # no-op; override to unlock motors, restore actuator settings, etc.

    def _velocity_relaxation_status(
        self, default_body_name: str, body_getter
    ) -> ResetRelaxationStatus:
        ...  # shared velocity-threshold check used by RigidBody and Articulation
```

Hook requirements:

- Hooks must not call `sim.stepForward()` or `sim.stepTo(...)`.
- Hooks must be idempotent across failed resets.
- `finalize_reset_relaxation()` must tolerate being called after a partial
  preparation failure.
- `reset_relaxation_status()` must report only the asset's own state.
- An asset with enabled relaxation must override `reset_relaxation_status()` or
  inherit a concrete implementation. Calling the base raises `NotImplementedError`
  and propagates through the scene's relaxation loop.
- Disabled assets are silently skipped; no warning is emitted.
- Assets with `RelaxationCfg` should implement the default velocity-based check by
  resolving configured bodies, or their asset-local default body when the list
  is empty, and testing linear and angular velocity against the configured
  thresholds.
- Existing vehicle zero-speed motor locking should move from `reset()` into the
  prepare/finalize hooks.

Fixed-step hints may be kept temporarily as migration helpers, but they should
not be the primary hook. The long-term API should be status-based.

## Event API Changes

`relax_system` should be removed from task reset-event configs and removed from
the public reset-event API once no built-in configs reference it.

## Failure Policy

Default behavior should fail fast.

If relaxation cannot complete or stability is not reached within the configured
budget, raise a `RuntimeError` with enough context to identify the task, number
of steps, required participants, failing participants, and last reported
metrics. Do not silently retry from baseline by default, because automatic
retries can hide nondeterministic or physically invalid reset states.

An explicit retry policy can be added later if a task has a known recoverable
failure mode. That policy should be configured and logged, not implicit.

## Acceptance Criteria

- `InteractiveScene.reset()` does not call `sim.stepForward()` or `sim.stepTo`.
- Asset `reset()` methods do not call `sim.stepForward()` or `sim.stepTo`.
- Built-in reset events do not call `sim.stepForward()` or `sim.stepTo`.
- All reset-time stepping goes through `InteractiveScene.post_reset_relaxation()`.
- `ManagerBasedEnv.reset()` applies reset events before calling
  `scene.post_reset_relaxation()`.
- Initial observations, rewards, costs, and termination state are computed after
  `scene.post_reset_relaxation()`.
- `scene.post_reset_relaxation()` leaves the simulation timestamp at `0.0`.
- Scene relaxation aggregates per-asset `reset_relaxation_status()` results and
  requires all required participants to be relaxed for the configured stable
  step count.
- `RelaxationCfg` supports body-level linear and angular velocity thresholds.
- Reset events that set joints or root poses do not refresh asset reset
  baselines.
- Tests cover reset ordering, centralized stepping, asset prepare/finalize
  hooks, per-asset status aggregation, `RelaxationCfg` velocity checks, and the
  baseline immutability rule.

# Plan: Scene-Owned Reset Relaxation

## Goal

Implement the reset model described in
`_spec/scene-owned-reset-relaxation.md`: restore canonical scene state, apply
episode-specific reset events, then relax the reset state through
`InteractiveScene.post_reset_relaxation()`.

## Pre-Migration Targets

- `KomatsuExcavator.reset()` owned 60 `sim.stepForward()` calls.
- `Forwarder895.reset()` owned 5 `sim.stepForward()` calls.
- `agxcave.agxenvs.mdp.events.relax_system()` owned event-level
  `sim.stepTo(t)` relaxation.
- `ManagerBasedEnv.reset()` called `scene.reset()` before
  `EventManager.reset()`, which is only correct once `scene.reset()` is
  restore-only.

## Implementation Steps

1. Add reset relaxation config and result types.
   - Add `ResetRelaxationCfg` to `agxcave/agxenvs/scene/interactive_scene_cfg.py`.
   - Add reusable `RelaxationCfg` and `RelaxedBodyCfg` config classes for
     asset-local relaxation-state criteria.
   - Add a small `ResetRelaxationResult` dataclass near
     `InteractiveScene` or in a scene reset helper module.
   - Add `ResetRelaxationStatus` so assets can report whether they are relaxed
     and which metrics are still failing.
   - Treat `max_steps` as a safety budget, not as the definition of relaxed.

2. Add optional asset relaxation hooks.
   - Add `prepare_reset_relaxation()`, `reset_relaxation_status()`, and
     `finalize_reset_relaxation()` to `AssetBase`. Prepare and finalize are
     no-ops; `reset_relaxation_status` raises `NotImplementedError`.
   - The scene identifies participants solely by `relaxation.enabled=True`;
     disabled assets are silently skipped.
   - An asset with `relaxation.enabled=True` that does not override
     `reset_relaxation_status()` will raise `NotImplementedError` when the scene
     calls it during the relaxation loop.
   - Keep any fixed-step hint only as a temporary migration fallback.

3. Add default body-velocity status helpers.
   - Add `_velocity_relaxation_status(default_body_name, body_getter)` to
     `AssetBase` — the shared pattern of building `body_cfgs` with a fallback
     and calling `velocity_status_for_bodies`.
   - `RigidBody.reset_relaxation_status` delegates to it with the AGX body name
     and its own body getter.
   - `Articulation.reset_relaxation_status` delegates to it with
     `reference_body_name` and `get_rigid_body`.
   - Return a status with failing body names and measured velocities when an
     asset is not relaxed.
   - Let assets opt out with `RelaxationCfg(enabled=False)`.

4. Move vehicle relaxation setup out of asset reset methods.
   - In `KomatsuExcavator`, keep `reset()` limited to cached body, constraint,
     assembly, and target restoration.
   - Move zero-speed motor locking into `prepare_reset_relaxation()`.
   - Move unlocking into `finalize_reset_relaxation()`.
   - `ArticulationCfg` defaults to `RelaxationCfg()` so all articulations, including
     the excavator and forwarder, opt into reference-body settling automatically.
     Vehicle configs no longer need to set `relaxation` explicitly.
   - Set scene `max_steps` high enough to cover current behavior during the
     migration: 60 steps for excavator tasks. Forwarder tasks should fail on
     unstable state and use the tuned budget required by status convergence.

5. Implement `InteractiveScene.post_reset_relaxation()`.
   - Collect participating assets (all with `relaxation.enabled=True`).
   - Call prepare hooks on all participants in deterministic asset order.
   - Set the simulation timestamp to `0.0` before stepping.
   - Step the simulation centrally with `self.sim.stepForward()`.
   - After each step, collect `reset_relaxation_status()` from all participants.
   - Track aggregate relaxed state across required participants.
   - Require all required participants to be relaxed for `stable_steps`
     consecutive steps.
   - Stop at `max_steps` and raise when `fail_on_unstable=True`.
   - Always call finalize hooks on all participants in a `finally` block.
   - Restore the simulation timestamp to `0.0` before returning or raising.
   - Return `ResetRelaxationResult` and log or expose it through reset extras.
   - Field validation (`max_steps >= 0`, `stable_steps >= 1`,
     `log_every_n_steps >= 0`) lives in `ResetRelaxationCfg.__post_init__`,
     not in this method.

6. Reorder `ManagerBasedEnv.reset()`.
   - Keep seeding first.
   - Call `self.scene.reset()` for canonical restore.
   - Compute curriculum state before reset events if events depend on it.
   - Reset only the managers needed to provide event inputs before
     `EventManager.reset()`.
   - Call `EventManager.reset()` for episodic initialization.
   - Call `self.scene.post_reset_relaxation()`.
   - Reset or compute observation, reward, cost, and termination state only
     after relaxation.
   - Preserve teleoperation reset behavior, but ensure any scene-dependent
     decorator update happens after the reset state is settled.

7. Migrate event relaxation.
   - Find all built-in task configs that use `relax_system`.
   - Remove those reset-event terms.
   - Add scene-level `ResetRelaxationCfg` to the affected task configs.
   - Convert old relaxation duration or step behavior into temporary
     `max_steps` budgets only; convergence should come from asset
     `RelaxationCfg` status.
   - Add required asset-local `RelaxationCfg` entries for the bodies that
     determine whether each affected task is settled.
   - Remove `relax_system` once no built-in configs reference it.

8. Add tests.
   - Add a fake simulation/asset scene test that proves
     `InteractiveScene.post_reset_relaxation()` calls prepare, steps until
     asset status is relaxed for the required number of stable steps, and calls
     finalize.
   - Add a failure-path test proving finalize runs when stepping raises.
   - Add a failure-path test proving unstable required assets fail at
     `max_steps` with useful status details.
   - Add `RelaxationCfg` velocity tests for at least one rigid body or fake
     articulation body resolver.
   - Add an environment reset-order test with fakes or monkeypatching:
     `scene.reset()`, `event_manager.reset()`,
     `scene.post_reset_relaxation()`, then initial observation/reward/cost
     computation.
   - Add or update tests proving vehicle `reset()` no longer steps the
     simulation.
   - Add or keep tests proving reset events and asset reset do not refresh
     asset reset baselines.

9. Update documentation.
   - Update `docs/reset.md` after implementation so "current behavior" no
     longer lists hidden asset/event stepping.
   - Document scene-level reset relaxation config, `RelaxationCfg`, asset lifecycle
     hooks, and asset status aggregation.

## Verification

Run the scoped checks first:

```bash
uv run ruff check
uv run ruff format
```

Run targeted tests for changed reset behavior:

```bash
uv run pytest -k "reset or event or interactive_scene"
```

Before running the full suite, check that `AGX_DIR` is set. If it is not set,
source the local AGX Dynamics environment first. Ask before running the full
`uv run pytest` suite because it can take time.

## Decisions

- Prefer asset-local `RelaxationCfg` velocity checks over scene-wide velocity
  checks; the scene should aggregate statuses, not interpret every asset type.
- Empty `RelaxationCfg.bodies` defaults are asset-local: rigid bodies evaluate
  themselves, articulations evaluate `reference_body_name`, and tasks can still
  override with explicit bodies when needed.
- Fail fast on relaxation failure by default. Do not silently retry from
  baseline unless a task adds an explicit, logged retry policy later.
- Remove `relax_system` once no built-in configs reference it.
- Participant detection is `relaxation.enabled` only — no method-override
  introspection. A missing `reset_relaxation_status` override raises at call
  time, not at collection time.
- Shared velocity-check logic lives in `AssetBase._velocity_relaxation_status`;
  `RigidBody` and `Articulation` both delegate to it.
- `ResetRelaxationCfg.__post_init__` owns field validation so bad configs fail
  at construction rather than at the first relaxation call.

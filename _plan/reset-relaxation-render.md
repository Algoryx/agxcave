# Plan: Render Reset Relaxation

## Goal

Add a `render` option to `ResetRelaxationCfg` so `InteractiveScene.post_reset_relaxation()`
can draw OSG graphics per relaxation step instead of always stepping headlessly.
This is useful for visually debugging why a scene fails to relax or for tuning
`max_steps`/`stable_steps`, without adding a second rendering code path.

As part of this, `InteractiveScene` is simplified to depend on a single
`sim_ctx: SimulationContext`, instead of separately taking raw `sim`/`app`/`root`.
This removes the awkward state where a caller could hand the scene raw AGX
handles with no way to render/step centrally, and lets `post_reset_relaxation()`
reuse `SimulationContext.step()` unconditionally instead of branching.

## Current Behavior

- `ResetRelaxation` (`agxcave/agxenvs/relaxation.py`) never steps the sim
  itself. It only manages prepare/finalize lifecycle hooks, stability
  tracking, and logging; the caller steps and calls `calc_relaxation_result()`.
- `InteractiveScene.post_reset_relaxation()` (`agxcave/agxenvs/scene/interactive_scene.py`)
  owns the step call and always calls `self.sim.stepForward()` directly —
  headless, never rendered.
- `InteractiveScene.__init__(self, cfg, sim, app, root=None)` takes raw AGX
  handles. Only `ManagerBasedEnv` builds these from a `SimulationContext`
  (`self.sim = self._sim_ctx.sim`, etc.); every other caller fetches raw
  `sim`/`app`/`root` via `agxPythonModules.utils.environment.simulation()` /
  `application()` / `root()`, with no `SimulationContext` at all. Call sites:
  `manager_based_env.py`, `tests/test_interactive_scene.py`,
  `tests/test_kinematic_chain.py`, `tests/test_task_space_actions.py`, and six
  scripts under `scripts/excavator_model/`, `scripts/panda_dev/`, `scripts/debug/`.
- `SimulationContext.step(render)` (`agxcave/agxenvs/sim/simulation_context.py`)
  is the one existing, tested rendering path: `sim.stepForward()` then either
  `app.executeOneStepWithGraphics(timer)` or `executeOneStepWithoutGraphics()`.
  `ManagerBasedEnv.step()` already calls it this way for every regular step,
  including when `render_interval == 0` (so `executeOneStepWithoutGraphics()`
  is already proven safe in fully headless mode).
- `SimulationContext.__init__` enforces a process-wide singleton
  (`_singleton` class attribute) and always *creates* a new `agxSDK.Simulation`
  / `agxOSG.ExampleApplication` — it has no path for wrapping an
  already-running sim/app.
- Of the non-`ManagerBasedEnv` callers, six scripts
  (`excavator_gamepad_control.py`, `panda_gamepad_control.py`,
  `load_panda.py`, `excavator_observer_viewer_debug.py`,
  `excavator_embedded_rocks.py`, `panda_task_space_action_debug.py`) call
  `agxPythonModules.utils.environment.init_app(...)`, which runs a **blocking**
  `app.run()` event loop with `autoStepping=True` — they never call
  `sim.stepForward()` or `SimulationContext.step()` themselves; AGX steps them
  natively. One script (`excavator_reset_smoke_test.py`) and the pytest
  fixtures (`conftest.py`) do their own manual `autoStepping=False` +
  `sim.stepForward()` / `app.executeOneStepWithGraphics(timer)` loop, owning
  their own `agx.HighAccuracyTimer`.

## Implementation Steps

1. Add the config field.
   - Add `render_relaxation: bool = False` to `ResetRelaxationCfg`
     (`agxcave/agxenvs/relaxation_cfg.py`), documented like the existing
     fields. No `__post_init__` change — it's a bool with no local invariant.

2. Add a non-owning wrap constructor to `SimulationContext`
   (`agxcave/agxenvs/sim/simulation_context.py`).
   - Add `SimulationContext.create_from_agx_env(sim, app, root, timer=None) -> SimulationContext`:
     builds an instance via `cls.__new__(cls)`, sets `_sim`, `_app`, `_root`
     directly from the given objects, sets `_timer = timer or agx.HighAccuracyTimer(True)`,
     `_dt = sim.getTimeStep()`, and an `_attached = True` marker.
   - Does **not** touch `_singleton` (attached instances aren't process-owning)
     and does **not** call `app.setAutoStepping(...)` (must not disturb a
     caller's existing autostepping mode, since `init_app()`-driven scripts
     rely on `autoStepping=True` and never call `.step()`).
   - `__init__` sets `self._attached = False` so `close()` can check
     `if self._attached: raise ...` directly, without a `getattr` fallback.
     Guards against calling `close()` on an instance created via
     `create_from_agx_env()` — it doesn't own AGX process teardown, so closing
     it would be wrong.

3. Make `InteractiveScene` depend on `sim_ctx` only.
   - Change `InteractiveScene.__init__(self, cfg: InteractiveSceneCfg, sim_ctx: SimulationContext) -> None`,
     removing the `sim`, `app`, `root` params. Set
     `self.sim = sim_ctx.sim`, `self.app = sim_ctx.app`, `self.root = sim_ctx.root`,
     and `self._sim_ctx = sim_ctx`.
   - Import `SimulationContext` normally (no import-cycle risk: `agxcave.agxenvs.sim`
     does not import from `agxcave.agxenvs.scene`).

4. Simplify `post_reset_relaxation()`'s step call.
   - Replace `self.sim.stepForward()` in the `while not relaxation.done:` loop
     with `self._sim_ctx.step(render=self.cfg.reset_relaxation.render_relaxation)`. No
     `None` check needed — `sim_ctx` is now mandatory, so this is an
     unconditional one-line change, not a branch.

5. Wire it through `ManagerBasedEnv`
   (`agxcave/agxenvs/manager_based_env.py`).
   - Change the scene construction call to
     `self.scene = InteractiveScene(cfg.scene, sim_ctx=self._sim_ctx)`.

6. Migrate every other `InteractiveScene` call site to build a `sim_ctx` via
   `SimulationContext.create_from_agx_env(...)`:
   - `conftest.py`: add a `sim_ctx` fixture layered on the existing
     `simulation`/`application` fixtures:
     `SimulationContext.create_from_agx_env(simulation, application, application.getSceneRoot())`.
   - `tests/test_interactive_scene.py`, `tests/test_kinematic_chain.py`,
     `tests/test_task_space_actions.py`: use the new `sim_ctx` fixture instead
     of separate `sim=`, `app=`, `root=` args.
   - The six `init_app()`-driven scripts: replace
     `sim=simulation(), app=application(), root=root())` with
     `sim_ctx=SimulationContext.create_from_agx_env(simulation(), application(), root())`.
     No behavior change — these scripts never call `.step()`, so wrapping is
     purely a signature adapter.
   - `scripts/debug/excavator_reset_smoke_test.py`: pass its existing local
     `timer` through: `SimulationContext.create_from_agx_env(sim, app, root, timer=timer)`,
     so its own manual `app.executeOneStepWithGraphics(timer)` calls and any
     `sim_ctx.step(render=True)` calls (if this script ever exercises
     relaxation rendering) share one timer instead of two independent ones.

7. Validate the config combination.
   - In `ManagerBasedEnvCfg.validate()` (`agxcave/agxenvs/manager_based_env_cfg.py`),
     after the existing `assert self.decimation >= 1`, add:
     ```python
     if self.scene.reset_relaxation.render_relaxation:
         assert not (self.sim.headless and self.sim.render_interval == 0), (
             "scene.reset_relaxation.render_relaxation requires a graphics context: "
             "disable sim.headless or set sim.render_interval > 0."
         )
     ```
     This matches the actual condition in `SimulationContext.__init__` where
     `-a` (no graphics context at all) is only added when
     `headless and render_interval == 0` — plain `render_interval > 0` would
     incorrectly reject the valid `headless=False, render_interval=0` case,
     which still has a window.

8. Update tests (`tests/test_interactive_scene.py`).
   - The `InteractiveScene.__new__(...)`-based fake-scene tests for
     `post_reset_relaxation()` must set `scene._sim_ctx = ...` (a fake with a
     recording `step(render)`, per this repo's rule against broadening
     production code for test-only fakes — no `getattr` fallback in
     production code).
   - Add `test_interactive_scene_post_reset_relaxation_steps_with_render_flag`:
     fake `sim_ctx.step(render)` records the `render` arg passed each
     relaxation iteration; assert it matches `cfg.render_relaxation` (add cases for both
     `True` and `False`) and that `sim.stepForward()` is never called directly
     (stepping now always goes through `sim_ctx.step`).
   - Update `test_uniform_gravity_scene` and any other real-AGX-fixture test
     that constructs `InteractiveScene` directly to use the new `sim_ctx`
     fixture.

9. Add cfg validation tests.
   - New file `tests/test_manager_based_env_cfg.py` (no dedicated validation
     test file exists yet):
     - rejects `render_relaxation=True` with `headless=True, render_interval=0`.
     - allows `render_relaxation=True` with `render_interval=1` (headless or not).
     - allows `render_relaxation=True` with `headless=False, render_interval=0`.

10. Update documentation.
    - `docs/reset.md`: add `render_relaxation: bool = False` to the shown
      `ResetRelaxationCfg` example, and add a short paragraph near the
      relaxation-phase description explaining that `render_relaxation=True` delegates to
      `SimulationContext.step(render=True)` (the same path
      `ManagerBasedEnv.step()` uses) and requires a graphics context, enforced
      by `ManagerBasedEnvCfg.validate()`.
    - Briefly mention `SimulationContext.create_from_agx_env()` wherever `InteractiveScene`
      construction is documented (if anywhere), since its constructor
      signature changed.

## Verification

```bash
uv run ruff check
uv run ruff format
uv run pytest -k "interactive_scene or manager_based_env_cfg or kinematic_chain or task_space_actions"
```

Ask before running the full `uv run pytest` suite (it's slow); check
`AGX_DIR` is set first if not.

Manual smoke check:
- Construct a `ManagerBasedEnv` with `scene.reset_relaxation.render_relaxation=True` and
  `sim.render_interval=1`, confirm `env.reset()` draws OSG frames during
  relaxation without raising.
- Run one `init_app()`-driven script (e.g.
  `scripts/panda_dev/load_panda.py`) after its `sim_ctx=SimulationContext.create_from_agx_env(...)`
  update and confirm it still opens a window and steps normally, to prove
  `create_from_agx_env()` doesn't disturb autostepping.

## Decisions

- `ResetRelaxation` (`relaxation.py`) needs no changes — it never steps the
  sim; `InteractiveScene.post_reset_relaxation()` already owns the step call.
- `InteractiveScene` takes `sim_ctx` only, not separate `sim`/`app`/`root`.
  This was the user's explicit direction; it also lets
  `post_reset_relaxation()` collapse from a render/no-render branch into one
  unconditional `sim_ctx.step(render=...)` call.
- `SimulationContext.create_from_agx_env(...)` is a **non-owning** wrap constructor: it
  doesn't register the process singleton and doesn't call
  `close()`-compatible teardown, because most of its callers (pytest fixtures,
  `init_app()`-driven scripts) don't own the AGX process lifecycle either —
  the existing fixture/script already handles that. Without this exemption,
  giving every `InteractiveScene` caller a real, singleton-registering
  `SimulationContext` would make more than one pytest test in the same
  process (or a script alongside any other AGX setup) fail with
  `SimulationContext`'s existing `"already exists"` guard.
- `create_from_agx_env()` never changes `app.setAutoStepping(...)`. Six of the nine
  non-`ManagerBasedEnv` call sites run under `init_app()`'s blocking
  `app.run()` with autostepping on and never call `.step()` themselves;
  forcing autostepping off there would silently stop their simulations from
  advancing.
- The `render_interval > 0` cross-field check is written as
  `not (headless and render_interval == 0)` to match
  `SimulationContext.__init__`'s actual no-graphics condition exactly, rather
  than overshooting and rejecting the valid `headless=False, render_interval=0`
  configuration (window exists, just never drawn to during normal steps).
- Found and fixed a pre-existing bug while adding the cross-field check:
  `configclass()` (`agxcave/agxenvs/utils/configclass.py`) unconditionally did
  `setattr(cls, "validate", _validate)`, silently overwriting
  `ManagerBasedEnvCfg`'s own `validate()` (the only custom `validate` in the
  codebase) with the decorator's generic MISSING-field checker. This meant
  `ManagerBasedEnvCfg.validate()`'s asserts — `decimation >= 1`, required cfgs,
  and the new render/render_interval check — never actually ran via
  `cfg.validate()`. Fixed by combining the two (generic check first, so a
  `MISSING` field is reported clearly before a user assert trips on it),
  mirroring how `__post_init__` is already combined rather than overwritten a
  few lines above it.

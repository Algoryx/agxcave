# Code Review: feature/simulation-num-threads

- Branch: `feature/simulation-num-threads`
- HEAD: `a33655ff`
- Base: `origin/main` at `e59fe97a8c3529b690fa11e1f6c0b01146a5517d` (merge base with HEAD; explicitly requested comparison)
- Reviewed: 2026-10-24
- Scope: Committed branch diff and working tree; working tree was clean before this report.
- Original review verification: `uv run pytest tests/test_simulation_context.py tests/test_update_class_from_dict.py -q` (52 passed); `uv run --no-cache --no-sync pytest tests/test_configclass_dict.py -q` (11 passed); `uv run ruff check` (passed); `uv run ruff format --check` (434 files already formatted); `git diff --check origin/main...HEAD` (passed). Additional Python probes used `uv run --no-cache --no-sync`: configuration round trips across all 26 registered tasks and Hydra startup comparisons against the updater from `origin/main`. Targeted Pyright reported 34 errors and 6 warnings, including unresolved third-party and AGX imports; a reliable branch-versus-main type-check comparison was not established. The full pytest suite was not run.
- Follow-up verification (2026-10-24): Both high-priority findings are resolved in the working tree. `uv run --no-cache --no-sync pytest tests/test_task_config_roundtrip.py tests/test_update_class_from_dict.py tests/test_simulation_context.py tests/test_configclass_dict.py tests/test_configclass_copy.py tests/test_configclass_helpers.py tests/test_configclass_validate.py tests/test_named_contact_materials.py tests/test_play_cli.py -q --tb=short` passed all 308 tests. All 26 registered task configurations pass dictionary and saved-YAML round trips through the CLI save/load helpers. Franka lift, Trenching, and WARA reach Hydra callbacks without simulation construction. Ruff check passed, Ruff format left all 435 files unchanged, and `git diff --check` passed. Targeted Pyright still has unresolved third-party/AGX imports, resulting import-guard diagnostics, and existing `class_to_dict` return-type errors; a reliable comparison with main remains unavailable. The full pytest suite was not run.

## Purpose of Changes

Allow callers and Hydra users to set AGX's process-wide worker thread count through `SimulationCfg.num_threads`. Leaving it as `None` preserves the current AGX setting; explicit values must be positive integers, excluding booleans.

The branch also changes scalar dictionary and Hydra overrides to validate against field annotations. This permits setting optional fields initially holding `None` and required fields holding `MISSING`, and permits transitions between declared union members.

## Architectural Changes Made

`SimulationContext` validates and applies the thread setting through `agx.setNumThreads()` before constructing the simulation and viewer. The setting is process-wide and persists after the context closes.

The shared configuration updater now resolves scalar annotations across the class hierarchy and validates ordinary types, unions, `Any`, `None`, and `Literal`. Unavailable annotations retain the previous current-value-based validation. Annotation lookup is shared with mapping validation; container recursion and callable conversion retain their existing paths. Because Hydra reapplies the complete serialized configuration, scalar validation affects unchanged task defaults as well as explicit overrides and saved configuration loading.

Tests cover explicit and preserved thread counts, invalid values, a Hydra override using the bare `ManagerBasedEnvCfg`, and scalar annotation handling. The release log documents both changes.

## Resolved Important Changes

### high1 - Correct existing AGX solver annotations before enforcing them (resolved)

- Location: `agxcave/agxenvs/utils/dict.py:161`; related declaration: `agxcave/agxenvs/scene/materials/contact_material_cfg.py:80`.
- Issue: The new annotation check rejects an unchanged `FrictionModelCfg.solve`. It is annotated as `agx.FrictionModel`, but `agx.FrictionModel.DIRECT` and the other solver constants are Python integers in the active AGX bindings. Consequently, even `cfg = FrictionModelCfg(); cfg.from_dict(cfg.to_dict())` raises `ValueError`. Hydra applies the entire configuration before running the task, so existing Franka/GoFa lift, rock capturing, reaching, and forwarder tasks now fail at startup without any environment overrides. An actual Hydra invocation for `agxcave/Lift-Cube-Franka-v0` failed at `/scene/left_finger_cube_cm/friction_model/solve`; its callback was reached using the `origin/main` updater.
- Suggested change: Update the solver field's annotation to match the concrete AGX constant type as part of introducing annotation enforcement, and audit other AGX scalar defaults for the same mismatch. Add coverage using real registered task configurations.
- Verification: Round-trip `FrictionModelCfg().to_dict()` through `from_dict()`, then run Hydra configuration resolution for `agxcave/Lift-Cube-Franka-v0` and a terrain/contact-material task. Both must reach the task callback with their default solver setting intact.
- Resolution: `FrictionModelCfg.solve` now declares `int`, retaining `agx.FrictionModel.DIRECT` as its default. The dedicated friction-model regression, all 26 task dictionary/YAML round trips, and all three real-task Hydra callbacks pass.

### high2 - Accept integer values used by existing float fields (resolved)

- Location: `agxcave/agxenvs/utils/dict.py:210`.
- Issue: Using only `isinstance(value, annotation)` rejects integer values for float annotations, including defaults and constructor values already used throughout the tasks. `LoadOrGenerateAndSetSlopeCfg.slope_deg` is annotated as `float` but defaults to `8`, Trenching sets it to `1`, and WARA constructs `SkyBoxCfg(size=500)` although `size` is annotated as `float`. Hydra therefore rejects these unchanged values before task startup. Actual Hydra runs for `agxcave/Trenching-v0` and `agxcave/Wara-Lift-Part-Easy-Policy-v0` failed at `slope_deg` and `sky_box/size`, respectively; both reached their callbacks using the `origin/main` updater. Together with high1, direct configuration round trips failed for 25 of the 26 registered tasks on this branch, versus zero failures with the base updater.
- Suggested change: Explicitly accept or normalize integer inputs for float annotations, including float members of unions, while retaining rejection of unrelated scalar types. Ensure existing serialized configurations with integer-valued float fields remain loadable.
- Verification: Add scalar update tests for integer values in float and optional-float fields, including a field initially holding a float. Round-trip `LoadOrGenerateAndSetSlopeCfg(slope_deg=1)` and `SkyBoxCfg(size=500)`, and verify Trenching and WARA Hydra configuration resolution reaches the callback without environment overrides.
- Resolution: Float annotations, including union members, accept integers without converting them. Integer fields reject floats (including `1.0`), numeric strings, and booleans. Float fields reject booleans and numeric strings unless another union member explicitly accepts them. Dedicated slope and WARA skybox tests preserve their integer-valued defaults, and Trenching/WARA Hydra callbacks pass.

## Additional Compatibility Fix Verified

After resolving the two reported failures, task round-trip tests exposed unsupported Python type aliases: four GoFa/WARA task-space configurations declare their IK solver through `JacobianInverseMethod`, an alias for allowed string literals. Scalar validation now checks the alias's underlying annotation. This preserves annotation enforcement and restores those tasks. Alias regressions cover valid numbers and optional values as well as invalid booleans and strings; all 26 task dictionary and saved-YAML round trips pass.

# Specification: OpenPLX 0.20.2 to 0.26.7 Migration

## Goal

Migrate the repository's OpenPLX models and Python OpenPLX bridge code from
OpenPLX 0.20.2 compatibility to OpenPLX 0.26.7 compatibility.

The migration must preserve the existing asset behavior, model names, signal
interface names, joint lookup conventions, and tests for OpenPLX-backed assets.
The target is OpenPLX 0.26.7, so migration notes for OpenPLX 0.27.0 are out of
scope.

In scope:

- OpenPLX model files under `agxcave/**/*.openplx`;
- OpenPLX model tests under `tests/**/*.openplx`;
- Python code that imports or wraps `openplx` and `agxOpenPLX`;
- documentation and release notes that state OpenPLX or AGX compatibility.

Out of scope:

- changing public asset, action, or observation semantics unless required by
  OpenPLX 0.26.7.

## Migration Inputs

Use the repository-local migration instructions in `_spec/openplx-migrations`:

- `migration_0_22_4_0_23_0.md`
- `migration_0_23_4_0_24_0.md`
- `migration_0_24_2_0_25_0.md`
- `migration_0_25_7_0_26_0.md`

## Workflow

1. Apply each migration instruction in the order listed
2. Validate by running `uv run pytest` once all migrations are done
3. Log errors found in 2 in _spec/migration-problems.md, then fix them and go back to 2 until all errors are fixed or you realize they cannot be fixed without human intervention.


## Current Repository Snapshot

An initial static inventory found 52 `.openplx` files under the `agxcave`,
`tests`, `scripts`, and `docs` search roots. The main model groups are:

- Franka Panda models in `agxcave/agxenvs/assets/Franka/Panda`;
- GoFa models in `agxcave/agxenvs/assets/GoFa/models`;
- Komatsu excavator models in `agxcave/agxenvs/assets/KomatsuExcavator/openPLX`;
- Komatsu forwarder models in `agxcave/agxenvs/assets/KomatsuForwarder/openPLX`;
- Unitree G1 and H1 models in `agxcave/agxenvs/assets/unitree_*`;
- WARA rigid-body OpenPLX assets in `agxcave/agxenvs/assets/wara_assets`;
- rigid-body test fixtures in `tests/data/openplx`.

The relevant Python bridge code is concentrated in:

- `agxcave/agxenvs/assets/articulation.py`
- `agxcave/agxenvs/assets/rigid_body.py`
- `agxcave/agxenvs/assets/openplx_cfg.py`
- `agxcave/agxenvs/control/signals.py`
- `agxcave/agxenvs/control/joint_interface.py`
- `agxcave/agxenvs/control/joint_builder.py`
- `agxcave/agxenvs/control/controller_builder.py`

An initial static search did not find the documented old OpenPLX symbols:

- `MachineModeling.Bearings.*`
- `bearing_separation`
- `Vehicles.Bulldozers`
- `MachineModeling.Rippers`
- `DriveTrain.MechanicalDriveTrains.TwoWheelTemplate`
- `Vehicles.Bulldozers.Components.DriveTrains.DualTrack`
- `CoreConnectors`
- `Visuals.Materials.TextureMaterial`
- `SurfaceFeatures.Normals`

This reduces the expected text-edit surface, but it is not sufficient proof of
compatibility. The implementation must still load or compile the models using
OpenPLX 0.26.7.

## Implementation Steps

1. Establish and record the target environment.

   Verify `agxViewer --version` lists OpenPLX version 0.26.7

2. Inventory every OpenPLX file that must be migrated.

   Use a sorted file list as the migration checklist:

   ```bash
   find agxcave tests scripts docs -name '*.openplx' -print | sort
   ```

   Classify files as bundle configs, root load targets, included model
   components, generated WARA rigid-body assets, or test fixtures. Root load
   targets should receive explicit load/smoke coverage; included components can
   be verified through the roots that import them.

3. Apply the `0.22.4 -> 0.23.0` bundle changes.

   Update any old bearing namespaces:

   - `MachineModeling.Bearings.Base` to
     `MachineModeling.Components.Primitive.Bearing.Base`
   - `MachineModeling.Bearings.Pair` to
     `MachineModeling.Components.Composite.BearingPair`

   Rename `bearing_separation` to `length` only when it is the
   `MachineModeling.Components.Primitive.Link.Base` parameter. Do not rename
   unrelated domain variables without a loader/compiler error proving they are
   bundle API parameters.

   Ensure any bundle config that depends on `Vehicles` also has the dependency
   set expected by the target bundles. The Komatsu vehicle configs currently
   include both `Vehicles` and `Terrain`; keep that dependency.

4. Apply the `0.23.4 -> 0.24.0` vehicle namespace changes.

   Update absolute and relative vehicle namespace references:

   - `Vehicles.Bulldozers` to `Vehicles.Bulldozer`
   - `MachineModeling.Rippers` to `Vehicles.Ripper`
   - relative `Bulldozers` to `Bulldozer`
   - relative `Rippers` to `Ripper`
   - `DriveTrain.MechanicalDriveTrains.TwoWheelTemplate` to
     `Vehicles.DriveTrain.TwoWheelDifferential`
   - `Vehicles.Bulldozers.Components.DriveTrains.DualTrack` to
     `Vehicles.DriveTrain.DualTrackDifferential`
   - `CoreConnectors` to `BaseConnectors`

5. Apply the `0.24.2 -> 0.25.0` visual material changes.

   Replace `Visuals.Materials.TextureMaterial` with
   `Visuals.Materials.Material` plus
   `Visuals.Materials.SurfaceFeatures.BaseColor`.

   For constant texture materials, import the texture asset once and assign it
   with `base_color_map`. For inline materials, keep the material local but add
   the `BaseColor` trait and use the same imported texture reference. Reuse
   stable import aliases instead of duplicating imports for the same texture.

6. Apply the `0.25.7 -> 0.26.0` visual surface-feature rename.

   Replace `SurfaceFeatures.Normals` with `SurfaceFeatures.Normal` in both
   `Visuals.Materials` and `Visuals.Optics` namespaces.

7. Compile or load all migrated OpenPLX roots with OpenPLX 0.26.7.

   Prefer the OpenPLX compiler/checker supplied by the sourced target
   environment if one is available. If no standalone checker is available,
   verify through AGX load paths by loading representative roots with
   `application().loadOpenPlxFile(...)`.

   Required root coverage:

   - `agxcave/agxenvs/assets/KomatsuExcavator/openPLX/ExcavatorVariants.openplx`
   - `agxcave/agxenvs/assets/KomatsuForwarder/openPLX/ForwarderVariants.openplx`
   - `agxcave/agxenvs/assets/Franka/Panda/Variants/PandaWithTool.openplx`
   - `agxcave/agxenvs/assets/GoFa/models/gofa_variants.openplx`
   - `agxcave/agxenvs/assets/unitree_g1/openPLX/unitree_g1.openplx`
   - `agxcave/agxenvs/assets/unitree_g1/openPLX_with_hand/unitree_g1_with_hand.openplx`
   - `agxcave/agxenvs/assets/unitree_h1/openPLX/unitree_h1.openplx`
   - one-body WARA assets used by `OpenPlxRigidBody`
   - `tests/data/openplx/*.openplx`

8. Verify Python API compatibility against OpenPLX 0.26.7.

   Confirm these APIs still exist and preserve the expected behavior:

   - `agxOpenPLX.OptParams().withModelName(...)`
   - `agxOpenPLX.OptParams().withSignalQueues()`
   - `LoadResult.scene()`
   - `LoadResult.assembly().get()`
   - `LoadResult.getInputSignalQueue()`
   - `LoadResult.getOutputSignalQueue()`
   - `openplx.Physics.Signals.*InputSignal.create(...)`
   - output signal extraction through `as_real`, `as_int`, `as_bool`, `as_vec2`,
     and `as_vec3`

   If OpenPLX 0.26.7 provides a more explicit typed signal API, update
   `agxcave/agxenvs/control/signals.py` in that owner module rather than
   spreading version checks through controllers or assets.

9. Update tests, docs, and release notes.

   Add or adjust tests only where the migration changes behavior or where a
   loader compatibility gap is discovered. Update docs and `releaselog.md` if
   the supported AGX/OpenPLX environment changes.

## Verification

Run the static migration audit after edits:

```bash
rg -n "MachineModeling\\.Bearings|bearing_separation|Vehicles\\.Bulldozers|MachineModeling\\.Rippers|DriveTrain\\.MechanicalDriveTrains\\.TwoWheelTemplate|Vehicles\\.Bulldozers\\.Components\\.DriveTrains\\.DualTrack|CoreConnectors|TextureMaterial|SurfaceFeatures\\.Normals" -g '*.openplx' agxcave tests scripts docs
```

Expected result: no matches, unless a match is intentionally retained with a
documented reason.

Run formatting and linting before handoff:

```bash
uv run ruff check
uv run ruff format
```

With `AGX_DIR` set and the OpenPLX 0.26.7 environment sourced, run targeted
tests that cover OpenPLX loading, signal queues, and bridge behavior:

```bash
uv run pytest tests/test_openplx_rigid_body.py tests/test_openplx_signal_timing.py tests/test_controller_builder.py tests/test_forwarder_reset_cache.py tests/test_named_contact_materials.py
```

Then run the full test suite:

```bash
uv run pytest
```

Manual smoke checks should load at least the excavator, forwarder, Franka, GoFa,
Unitree, and WARA OpenPLX roots listed in the implementation steps. For assets
with signal interfaces, verify that the configured `OpenplxCfg.signal_interface_name`
is present and that inputs/outputs can be resolved.

## Decisions

- Stop the migration at OpenPLX 0.26.7. Do not apply the `0.26.8 -> 0.27.0`
  migration note unless the target version changes.
- Treat the local migration notes as the minimum required source edits. The
  OpenPLX 0.26.7 parser and AGX loader are the source of truth for undocumented
  compatibility issues.
- Preserve existing model names and signal aliases so Python configs and trained
  workflows do not need avoidable changes.
- Keep Python compatibility fixes in the OpenPLX bridge modules that own the
  config/API contract, especially `openplx_cfg.py`, `signals.py`, `articulation.py`,
  and `rigid_body.py`.
- Do not add broad version-adapter logic unless OpenPLX 0.26.7 forces an API
  change that cannot be handled directly.
- Generated WARA assets in the repository may be edited as source assets for
  this migration, but generated experiment output must not be committed.

## Acceptance Criteria

- All in-repo `.openplx` source files compile or load in the OpenPLX 0.26.7
  environment.
- No documented pre-0.26 breaking symbols remain in `.openplx` files without a
  written exception.
- Existing OpenPLX-backed assets can be instantiated with their configured
  `model_name`, `model_path`, and `signal_interface_name`.
- OpenPLX signal input and output queues continue to work for joint control.
- Rigid-body OpenPLX fixtures and WARA one-body assets still load through
  `OpenPlxRigidBody`.
- Targeted OpenPLX tests pass in an environment with `AGX_DIR` set.
- `uv run ruff check` and `uv run ruff format` have been run before handoff.

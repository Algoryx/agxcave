# Specification: OpenPLX 0.26.7 to 0.30.3 Migration

## Goal

Make the repository's OpenPLX assets and Python bridge work with OpenPLX
0.30.3 supplied by AGX 2.42.3.0. Preserve model names, signal interfaces,
joint names, and existing asset behavior.

## Migration Inputs

Apply the repository-local notes in version order:

1. `_spec/openplx-migrations/migration_0_26_8_0_28_0.md`
2. `_spec/openplx-migrations/migration_0_28_0_0_29_0.md`
3. `_spec/openplx-migrations/migration_0_29_0_0_30_0.md`

## Implementation Steps

1. Inventory all `.openplx` files in `agxcave`, `tests`, `scripts`, and `docs`.
   Audit qualified and bundle-relative uses of the renamed pivot hinge,
   adaptive mate connector, linear cylinder, link connection, and tiltrotator
   APIs. Review inherited or imported tiltrotators that a text migration cannot
   resolve.
2. Apply the 0.26.8 to 0.28.0 renames, including cylinder connection traits
   and hinge output properties, wherever those APIs occur.
3. Apply the 0.28.0 to 0.29.0 linear cylinder family and configuration trait
   renames wherever those APIs occur.
4. Apply the 0.29.0 to 0.30.0 link connection renames. Preserve the old
   tiltrotator joint behavior by selecting the `Hinges` configuration on any
   standard tiltrotator or bucket assembly that uses it.
5. Check the Python OpenPLX bridge against 0.30.3, including load options,
   assembly access, signal queues, and typed signal conversion. Change the
   bridge only where the target API requires it. OpenPLX 0.30.3 exposes
   bundle-qualified AGX names; resolve loaded object names through the scene
   and use the configured namespace for task-level names created before load.
6. Update compatibility documentation and release notes, then add or adjust
   tests for any behavior changed by the migration.

## Verification

- Source AGX and confirm `agxViewer --version` reports OpenPLX 0.30.3.
- Re-run the static audit for every renamed API in the three migration notes.
- Run existing OpenPLX integration coverage for test fixtures, WARA rigid
  bodies, Franka, GoFa, Komatsu excavator and forwarder, Unitree, signal
  queues, and grippers. Load representative model roots through AGX where
  existing tests do not cover them.
- Run `uv run ruff check` and `uv run ruff format`.
- With the user's approval, run targeted OpenPLX integration test files and
  then `uv run pytest`. Record failures and fixes in
  `_spec/openplx-migrations/migration-problems.md`.

## Decisions

- The static source audit found 56 `.openplx` files and no uses of the
  breaking APIs named by these three migration notes. Therefore no textual
  model rewrite is planned unless the 0.30.3 loader reveals a compatibility
  problem.
- No in-repository model declares or inherits a standard tiltrotator by name;
  the excavator uses its own imported AGX model and signal interface. Do not
  add a `Hinges` trait without a corresponding standard tiltrotator instance.
- Keep version-specific fixes in the asset or control bridge that owns the
  relevant configuration contract. Avoid compatibility wrappers for obsolete
  OpenPLX versions.
- Keep `model_name` as the short OpenPLX selection name. Use
  `OpenPLXLoadCfg.namespace` only when the AGX namespace differs from the
  bundle name, as with `Panda.Variants`.

## Acceptance Criteria

- All repository OpenPLX models used by assets load in OpenPLX 0.30.3.
- Existing asset model names, signal interfaces, and joint lookups work.
- No documented pre-0.30 breaking symbol remains without an explanation.
- Ruff passes and the approved pytest coverage passes, or remaining failures
  are recorded with a concrete cause.

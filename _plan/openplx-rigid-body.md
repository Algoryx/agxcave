# OpenPLX rigid-body asset

## Goal

Add `OpenPLXRigidBodyCfg` in `rigid_body_cfg.py` for spawning one OpenPLX
rigid-body model through the existing `RigidBody` asset. It must support loading the file's
single model or a named model from a shared OpenPLX file.

## Implementation Steps

1. **Complete:** Expose `floor`, `box_a`, and `part_a_004` as one-body models
   in `wara_assets/Parts.openplx`; the smoke test loads each by name.
2. **Complete:** Add the config, exported from `agxcave.agxenvs.assets`.
   Reuse the rigid-body pose, velocity, reset, motion-control, and relaxation
   interface; let OpenPLX own its geometry, visuals, and file-defined
   materials.
3. **Implemented, awaiting AGX run:** Add focused tests for named-object
   loading and configured motion control. Add whole-file and invalid-model
   coverage after the loader smoke test has established the expected OpenPLX
   behaviour.
4. Run Ruff checks/formatting. After approval, run the focused pytest target;
   then try the object in the GoFa lift task. The GoFa lift config temporarily
   uses the named `part_a_004` asset for this trial.
   `scripts/debug/openplx_rigid_body_demo.py` opens a standalone AGX window
   containing the Wara floor, box, and `part_a_004`.
   `scripts/debug/openplx_rigid_body_separate_files_demo.py` demonstrates
   whole-file loading from the two smaller Wara OpenPLX files above a simple
   AGXCave floor.

## Verification

- `model_name` selects `floor`, `box_a`, and `part_a_004` from the shared
  Wara file.
- Errors identify the file/model and explain the one-body requirement.
- Existing rigid-body asset tests remain green.

## Decisions

- `OpenPLXRigidBodyCfg` selects the OpenPLX loading path in `RigidBody`.
  `RigidBody` remains a single-body asset, despite OpenPLX files being able
  to contain systems. With no `model_name`, loading is allowed only when the
  file resolves to exactly one rigid body; otherwise configuration must name a
  one-body model.
- `OpenPLXRigidBodyCfg` subclasses `RigidBodyCfg` and therefore shares the
  standard single-body lifecycle and physics configuration. The temporary
  dynamic `part_a_004` lift trial opts out of reset relaxation because the
  old cube reset height does not place its distinct collision shape at rest.
- The existing `Parts` model remains multi-body. The same file now also
  exposes separately loadable one-body models for the smoke test and GoFa
  lift-task trial.
- OpenPLX visual materials remain file-defined; `material_name` and `density`
  configure the physical AGX material used for collisions and contact-material
  lookup.
- A future ensemble asset should compose several `OpenPLXRigidBodyCfg` entries
  (or introduce an OpenPLX collection asset), rather than weakening this
  class's single-body contract.

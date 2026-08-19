# OpenPLX rigid-body asset

## Goal

Add `OpenPlxRigidBodyCfg` and `OpenPlxRigidBody` for spawning one explicitly
named OpenPLX body as an AGXCave rigid-body asset.

## Implementation Steps

1. **Complete:** Add `OpenPlxRigidBodyCfg` and `OpenPlxRigidBody`, exported
   from `agxcave.agxenvs.assets`. The asset inherits rigid-body pose, velocity,
   reset, motion-control, and relaxation behavior.
2. **Implemented, awaiting AGX run:** Add focused tests and a demo using the
   separate Wara OpenPLX assets.
3. Run Ruff checks/formatting and the focused pytest target; then verify the
   temporary GoFa lift-scene integration.

## Verification

- `body_name` selects the required single body from a separate OpenPLX file.
- Errors identify the file/body and explain the one-body requirement.
- Existing rigid-body asset tests remain green.

## Decisions

- `OpenPlxRigidBody` is a single-body asset, despite OpenPLX files being able
  to contain systems. `body_name` is required, even for a file containing one
  body, and the selected body must resolve to exactly one AGX rigid body.
- `OpenPlxRigidBodyCfg` subclasses `RigidBodyCfg` and therefore shares the
  standard single-body lifecycle and physics configuration.
- OpenPLX visual materials remain file-defined; `material_name` and `density`
  configure the physical AGX material used for collisions and contact-material
  lookup.
- Multiple OpenPLX bodies are composed with the existing `RigidBodyCollection`.

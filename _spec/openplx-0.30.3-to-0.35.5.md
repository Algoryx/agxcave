# OpenPLX 0.30.3 to 0.35.5 migration

## Goal

Complete AGXCave's compatibility fixes for OpenPLX 0.35.5, bundled with AGX
Dynamics 2.50.0.0.
Preserve model selections, configured namespaces, joint and signal interfaces,
and the units used in saved configurations.

## Existing support on main

Main already contains the Panda gripper's redirected mate
connector, the native joint stiffness and damping conversion APIs, the
`ContactMaterialParametersCfg.attenuation` field, and the AGX 2.50.0.0
entries in the compatibility matrix and package metadata.
The [0.31 connector migration](openplx-migrations/migration_0_30_0_0_31_0.md) and
[0.35 body specialization guide](openplx-migrations/migration_0_34_1_0_35_0.md)
provide upstream context.

## Implementation

- Anchor the imported Panda URDF world at the origin in `PandaWithTool.openplx`
  so SNAP places the arm relative to its base.
- Replace `surface_viscosity` with `friction_compliance` in
  `ContactMaterialParametersCfg` and update the Komatsu and Unitree H1
  configurations. Apply the new field through AGX's `setFrictionCompliance`
  using the existing config setter.
- Expose AGX attenuation through `Joint.actuator_attenuation`. Convert
  configured damping in the implicit controller using actuator stiffness and
  the simulation time step. Mimic controllers copy the source attenuation.
- Use `agx.Color` in scene rendering and scripts, and update the AGX Python type
  stubs for the rendering and actuator APIs.
- Update the getting-started prerequisites and AGX setup command.

## Verification

- Load Panda variants, GoFa 5 and 12 variants, Schunk grippers, Komatsu
  excavator and forwarder, Unitree G1 and H1 variants, WARA rigid bodies and
  OpenPLX fixtures.
- Check that the Panda hand lock joins the wrist to the gripper palm and
  retain motor parameter coverage across construction and reset.
- Verify that the implicit controller converts damping to attenuation and
  that the mimic controller inherits the native attenuation.
- Verify that the contact material setter passes attenuation and both
  friction compliance directions to AGX at two simulation time steps.
  Verify that playback restores the friction directions from saved configs.
- Run Ruff and the full pytest suite in the sourced environment. Record any
  remaining failures in the [migration history](openplx-migrations/migration-problems.md).

## Decisions

- Use the existing contact attenuation field. Migrating a configuration to
  `friction_compliance` requires only renaming the key. Keep the values and
  friction directions as configured. Keep joint controller damping coefficients
  and convert them at the AGX API boundary.
- Keep scene-based name resolution and the existing OpenPLX loader and control
  interfaces where the installed runtime supports them.

# WARA part G visual material

## Goal

Make the mixed plastic-and-metal WARA challenge part read clearly in agxRender3 while preserving its existing geometry, UV layout, physics, and task configuration.

## Implementation Steps

1. [x] Inspect the current UV atlas and identify which islands belong to plastic and exposed metal.
2. [x] Replace the ambiguous metallic and roughness atlases with physically meaningful values for the cast body, plastic parts, and fasteners.
3. [x] Keep the visual material in the part's OpenPLX asset; do not change its AGX contact material.
4. [x] Render the WARA scene from a fixed camera and adjust only material values needed for a convincing result.

## Verification

- Load the OpenPLX asset through AGXCave/agxRender3 without warnings.
- Compare a fixed-camera render before and after the material change.
- Confirm plastic is non-metallic, exposed metal has environment reflections, and neither surface is implausibly glossy.
- Run targeted WARA asset tests and formatting/checks for any source changes.

## Decisions

- Start with corrected texture atlases because this preserves the existing mesh and UV mapping.
- Split the visual mesh into material-specific geometry only if the atlas cannot express clean material boundaries.
- Treat base-colour textures as colour data and metallic/roughness textures as non-colour material data.
- Preserve the existing three atlas groups: neutral dull cast metal, dark moulded plastic, and cleaner steel fasteners.

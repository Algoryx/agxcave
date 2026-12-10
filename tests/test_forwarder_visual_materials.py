"""Check Forwarder finishes and color-only weathering through the native mapper."""

import agxCollide
import pytest

from visual_material_utils import load_asset, materials


@pytest.mark.parametrize(
    "filename, model",
    [
        ("forwarder895.openplx", "Forwarder895"),
        ("ForwarderVariants.openplx", "PrismaticVelocityForwarder"),
    ],
)
def test_forwarder_finishes_keep_weathering_separate_from_surface_properties(filename, model):
    with load_asset(f"KomatsuForwarder/openPLX/{filename}", model) as result:
        mapped = materials(result)
        profiles = (
            ("FrontFrame.visual_FrontFrame_Geometry_001_0", 0.48, 0.0, True),
            ("FrontFrame.visual_FrontFrame_Geometry_004_0", 0.62, 0.0, True),
            ("CraneArm.visual_CraneArm_Geometry_001_0", 0.62, 0.0, True),
            ("FrontRim_fl.visual_FrontRim_fl_Geometry_001_0", 0.58, 0.0, True),
            ("FrontTire_fl.visual_FrontTire_fl_Geometry_001_0", 0.9, 0.0, False),
            ("ClawInner.visual_ClawInner_Geometry_001_0", 0.48, 0.85, False),
            ("CraneCylinderRod.visual_CraneCylinderRod_Geometry_001_0", 0.16, 1.0, False),
            ("FrontFrame.visual_FrontFrame_Geometry_078_0", 0.06, 0.0, False),
        )
        for suffix, roughness, metallic, weathered in profiles:
            matches = [material for name, material in mapped.items() if name.endswith("." + suffix)]
            assert len(matches) == 1, suffix
            material = matches[0]
            assert material.getRoughness() == pytest.approx(roughness), suffix
            assert material.getMetallic() == pytest.approx(metallic), suffix
            for texture, expected in (
                (agxCollide.RenderMaterial.DIFFUSE_TEXTURE, weathered),
                (agxCollide.RenderMaterial.ROUGHNESS_TEXTURE, False),
            ):
                assert (material.hasTexturePath(texture) or material.hasTextureData(texture)) == expected, suffix

        for suffix, transparency in (
            ("FrontFrame.visual_FrontFrame_Geometry_078_0", 0.68),
            ("FrontTire_fl.visual_CollisionCylinder", 1.0),
        ):
            matches = [material for name, material in mapped.items() if name.endswith("." + suffix)]
            assert len(matches) == 1, suffix
            assert matches[0].getTransparency() == pytest.approx(transparency), suffix

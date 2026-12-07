"""Validate default GoFa and Schunk finishes without starting a viewer."""

import json
from pathlib import Path

import pytest

from visual_material_utils import assert_physics_matches, load_asset, materials

PHYSICS = json.loads((Path(__file__).parent / "data/gofa_material_physics.json").read_text())


@pytest.mark.parametrize("path", sorted(PHYSICS))
def test_robot_material_changes_preserve_native_masses_and_collision_volumes(path):
    with load_asset(path, PHYSICS[path]["model"]) as result:
        assert materials(result)
        assert_physics_matches(result, PHYSICS[path]["bodies"])


@pytest.mark.parametrize("control", ["Position", "Velocity", "Torque"])
def test_wara_gofa_and_gripper_have_separate_coating_and_metal_finishes(control):
    model = f"GoFa12WithWARASchunkEGU60And{control}Control"
    with load_asset("GoFa/models/gofa_12_variants.openplx", model) as result:
        mapped = materials(result)

        def material_at(suffix):
            matches = [material for name, material in mapped.items() if name.endswith(suffix)]
            assert len(matches) == 1, suffix
            return matches[0]

        for suffix, roughness, metallic in (
            ("link_2.visual_geometry.link_2_body1.link_2_body1_Mesh_1", 0.42, 0),
            ("base_link.visual_geometry.scene.base_link_body1_Mesh", 0.42, 0),
            ("link_6.visual_geometry.scene.link_6_body1_Mesh", 0.28, 0.9),
            ("tool.gripper_house.visual_gripper_house.gripper_house_001_Mesh", 0.32, 0.9),
            ("tool.gripper_house.visual_wrist_camera", 0.40, 0.75),
        ):
            material = material_at(suffix)
            assert material.getRoughness() == pytest.approx(roughness)
            assert material.getMetallic() == pytest.approx(metallic)

        # WARA fingers and mounts use a matte black coating rather than exposed metal.
        for suffix in (
            "tool.finger_1.visual_finger_1.Finger_60_Lshape_cb10_Mesh",
            "tool.finger_2.visual_finger_2.Finger_60_Lshape_cb10_Mesh",
            "tool.slide_block_1.visual_slide_block_1.slide_block_1_001_Mesh",
        ):
            material = material_at(suffix)
            assert material.getRoughness() == pytest.approx(0.5)
            assert material.getMetallic() == pytest.approx(0.0)
            color = material.getDiffuseColor()
            assert (color.x(), color.y(), color.z()) == pytest.approx((0.025, 0.026, 0.028))

        # Preserve the imported red and green detail meshes rather than painting the whole arm.
        for suffix, expected in (
            ("link_4.visual_geometry.link_4_body1_1.link_4_body1_Mesh_2", (1, 0, 0.058824)),
            ("link_5.visual_geometry.link_5_body1.link_5_body1_Mesh_1", (0, 1, 0)),
        ):
            color = material_at(suffix).getDiffuseColor()
            assert (color.x(), color.y(), color.z()) == pytest.approx(expected)


@pytest.mark.parametrize("variant", [5, 12])
@pytest.mark.parametrize("tool", ["NoTool", "SchunkEGU60"])
def test_base_gofa_finishes_are_inherited_with_and_without_tools(variant, tool):
    with load_asset(
        f"GoFa/models/gofa_{variant}_variants.openplx", f"GoFa{variant}With{tool}AndPositionControl"
    ) as result:
        mapped = materials(result)
        arm = [material for name, material in mapped.items() if ".tool." not in name]
        assert arm
        assert any(material.getRoughness() == pytest.approx(0.32) for material in arm)
        assert any(material.getRoughness() == pytest.approx(0.42 if variant == 12 else 0.48) for material in arm)
        assert any(material.getMetallic() == pytest.approx(0.9) for material in arm)

"""Validate WARA prop finishes, texture coordinates and unchanged physics."""

import json
import hashlib
from pathlib import Path

import agxCollide
import pytest

from visual_material_utils import ASSETS, assert_physics_matches, load_asset, materials

PHYSICS = json.loads((Path(__file__).parent / "data/wara_material_physics.json").read_text())


@pytest.fixture(scope="module", params=sorted(PHYSICS))
def asset(request):
    path = request.param
    with load_asset(path, PHYSICS[path]["model"]) as result:
        yield path, result


def test_authored_material_changes_preserve_native_masses_and_collision_volumes(asset):
    path, result = asset
    for name, expected in PHYSICS[path].get("visual_mesh_geometry", {}).items():
        # UV authoring must leave the original vertices, normals and face topology intact.
        lines = []
        for line in (ASSETS / path).with_name(name).read_text().splitlines():
            if line.startswith(("v ", "vn ")):
                lines.append(line)
            elif line.startswith("f "):
                lines.append(
                    "f " + " ".join("/".join((token.split("/")[0], token.split("/")[-1])) for token in line.split()[1:])
                )
        assert hashlib.sha256("\n".join(lines).encode()).hexdigest() == expected
    assert_physics_matches(result, PHYSICS[path]["bodies"])


def test_wara_parts_have_physical_finishes_and_keep_existing_color_maps(asset):
    path, result = asset
    mapped = materials(result)
    assert mapped
    folder = Path(path).parent.name
    profiles = {
        "box_a": (0.6, 0.0),
        "box_a_001": (0.6, 0.0),
        "box_b": (0.6, 0.0),
        "box_b.001": (0.6, 0.0),
        "part_a": (0.55, 0.0),
        "part_a.001": (0.55, 0.0),
        "part_a.002": (0.55, 0.0),
        "part_b": (0.42, 1.0),
        "part_b.001": (0.42, 1.0),
        "rack_a": (0.38, 0.85),
        "rack_b": (0.26, 1.0),
        "gray_screen": (0.95, 0.0),
        "pallet": (0.85, 0.0),
    }
    if folder in profiles:
        roughness, metalness = profiles[folder]
        for name, material in mapped.items():
            if "visual_inside" in name:
                continue
            assert material.getRoughness() == pytest.approx(roughness), name
            assert material.getMetallic() == pytest.approx(metalness), name
    # Existing UV maps must survive the material edits, including mixed metal/rubber parts.
    if list((ASSETS / path).parent.glob("*basecolor.png")):
        for material in mapped.values():
            assert material.hasTexturePath(agxCollide.RenderMaterial.DIFFUSE_TEXTURE) or material.hasTextureData(
                agxCollide.RenderMaterial.DIFFUSE_TEXTURE
            )
    if folder in ("box_a", "box_a_001", "box_b", "box_b.001"):
        for material in mapped.values():
            color = material.getDiffuseColor()
            assert (color.x(), color.y(), color.z()) == pytest.approx((0.0, 0.00202864, 0.419714))
            assert not material.hasTexturePath(agxCollide.RenderMaterial.DIFFUSE_TEXTURE)
            assert not material.hasTextureData(agxCollide.RenderMaterial.DIFFUSE_TEXTURE)
    if folder in ("part_d.001", "part_g.001"):
        # Mixed metal/rubber assemblies keep their authored UV masks; generic
        # whole-surface normal maps cannot follow those material boundaries.
        for material in mapped.values():
            for texture in (agxCollide.RenderMaterial.ROUGHNESS_TEXTURE, agxCollide.RenderMaterial.METALLIC_TEXTURE):
                assert material.hasTexturePath(texture) or material.hasTextureData(texture)
    if folder == "gray_screen":
        for material in mapped.values():
            assert material.hasTextureData(agxCollide.RenderMaterial.DIFFUSE_TEXTURE)
        for geometry in result.toAgxVisualsMapper().getAddedVisualGeometries():
            assert len(geometry.getShapes()[0].getRenderData().getTexCoordArray()) > 0
    if folder == "part_b":
        color = next(iter(mapped.values())).getDiffuseColor()
        assert (color.x(), color.y(), color.z()) == pytest.approx((0.56, 0.59, 0.62))


def test_pallet_layers_share_physics_but_have_different_grain_coordinates():
    samples = []
    for model in ("pallet", "pallet_middle", "pallet_bottom"):
        with load_asset("wara_assets/pallet/pallet.openplx", model) as result:
            body = list(result.assembly().get().getRigidBodies())[0]
            assert body.getMassProperties().getMass() == pytest.approx(25.0)
            collision = list(body.getGeometries())[0]
            box = collision.getShapes()[0]
            assert box.getVolume() == pytest.approx(
                PHYSICS["wara_assets/pallet/pallet.openplx"]["bodies"][0]["volumes"][0]
            )
            visual = list(result.toAgxVisualsMapper().getAddedVisualGeometries())[0]
            data = visual.getShapes()[0].getRenderData()
            samples.append([(uv.x(), uv.y()) for uv in data.getTexCoordArray()])
    assert samples[0] and len(samples[0]) == len(samples[1]) == len(samples[2])
    assert samples[0] != samples[1] != samples[2]
    # Grain is also varied between boards within each pallet, rather than
    # reusing the same fourteen cube-map coordinates for every board.
    assert all(len(set(sample)) > 40 for sample in samples)

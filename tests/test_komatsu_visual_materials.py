"""Exercise imported materials without starting a viewer or stepping the simulation."""

import errno
import shutil
from pathlib import Path

import agx
import agxCollide
import agxOpenPLX
import agxRender
import agxSDK
import pytest

from agxcave.agxenvs.assets import ASSETS_DIR
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import KOMATSU_EXCAVATOR_CFG


CAB_WINDOW_VISUALS = (
    "visual_FrontWindow",
    "visual_LowerDoorWindow",
    "visual_UpperDoorWindow",
    "visual_SideWindow",
    "visual_BackWindow",
    "visual_SideWindow2",
)


def _stage_read_only_asset(source: Path, destination: Path) -> None:
    """Share asset data when the temporary directory supports hard links."""
    try:
        destination.hardlink_to(source)
    except OSError:
        shutil.copyfile(source, destination)


def test_stage_read_only_asset_copies_when_hard_links_are_unavailable(tmp_path, monkeypatch):
    def reject_link(self, target):
        raise OSError(errno.EXDEV, "different filesystems")

    source = tmp_path / "source"
    source.write_bytes(b"asset fixture")
    destination = tmp_path / "staged"
    monkeypatch.setattr(Path, "hardlink_to", reject_link)

    _stage_read_only_asset(source, destination)

    assert destination.read_bytes() == source.read_bytes()
    assert not destination.samefile(source)


@pytest.fixture(
    scope="module",
    params=("KomatsuExcavator", "PrismaticVelocityExcavator", "HingeVelocityExcavator", "PrismaticEffortExcavator"),
)
def material_asset(request):
    init = agx.AutoInit()
    sim = agxSDK.Simulation()
    cfg = KOMATSU_EXCAVATOR_CFG.copy()
    cfg.plx_cfg.model_name = request.param
    if request.param == "KomatsuExcavator":
        cfg.plx_cfg.model_path = cfg.plx_cfg.model_path.with_name("excavatorPC138US.openplx")
    result = agxOpenPLX.load_from_file(
        sim,
        str(cfg.plx_cfg.model_path),
        agxOpenPLX.OptParams().withModelName(cfg.plx_cfg.model_name).withMapVisuals(True),
    )
    try:
        assert not list(agxOpenPLX.get_error_strings(result.errors()))
        visuals = {
            str(geometry.getName()): geometry for geometry in result.toAgxVisualsMapper().getAddedVisualGeometries()
        }
        yield cfg, sim, result, visuals
    finally:
        agxRender.clearScene()
        sim.cleanup()
        del result, init


def test_openplx_assigns_pbr_finishes_to_cached_meshes(material_asset):
    cfg, _, _, visuals = material_asset
    expected = {
        **{f"Body.{name}": (0.02, 0.0, 0.78) for name in CAB_WINDOW_VISUALS},
        "Body.visual_CabinBottom": (0.70, 0.0, None),
        "Boom.visual_boom-1": (0.70, 0.0, None),
        "ArmRod.visual_cylinder staff-1": (0.12, 1.0, None),
        "Body.visual_DarkCabinParts": (0.72, 0.0, None),
        "Bucket.visual_Bucket": (0.72, 0.65, None),
        "UnderCarriage.visual_Solid": (0.8, 0.0, None),
        "LeftRoller4.visual_LeftRollerCollision 4": (0.7, 0.45, None),
        "LeftRoller4.visual_Solid": (0.8, 0.0, None),
        "RightSprocket.visual_RightSprocket": (0.5, 0.75, None),
    }
    for name, (roughness, metallic, transparency) in expected.items():
        geometry = visuals[cfg.plx_cfg.get_full_name(name)]
        material = geometry.getShapes()[0].getRenderData().getRenderMaterial()
        assert material.getRoughness() == pytest.approx(roughness), name
        assert material.getMetallic() == pytest.approx(metallic), name
        if transparency is not None:
            assert material.getTransparency() == pytest.approx(transparency), name


def test_visual_overrides_preserve_masses_and_collision_shapes(material_asset, tmp_path):
    cfg, _, result, _ = material_asset
    baseline = tmp_path / "asset"
    source = cfg.plx_cfg.model_path.parent
    shutil.copytree(source, baseline / "openPLX")
    _stage_read_only_asset(source.parent / "excavator.agx", baseline / "excavator.agx")
    shutil.copytree(ASSETS_DIR / "cameras", tmp_path / "cameras")
    model = baseline / "openPLX" / "excavatorPC138US.openplx"
    text = model.read_text()
    start = text.index("    # Imported CAD visual materials")
    end = text.index("\n\nExcavatorWithCommonSignals is", start)
    model.write_text(text[:start] + text[end:])

    def physical_signature(load_result):
        return sorted(
            (
                str(body.getName()),
                body.getMassProperties().getMass(),
                sorted(
                    (shape.getType(), shape.getVolume())
                    for geometry in body.getGeometries()
                    if geometry.getEnableCollisions()
                    for shape in geometry.getShapes()
                ),
            )
            for body in load_result.assembly().get().getRigidBodies()
        )

    baseline_sim = agxSDK.Simulation()
    try:
        baseline_result = agxOpenPLX.load_from_file(
            baseline_sim,
            str(baseline / "openPLX" / cfg.plx_cfg.model_path.name),
            agxOpenPLX.OptParams().withModelName(cfg.plx_cfg.model_name).withMapVisuals(True),
        )
        assert not list(agxOpenPLX.get_error_strings(baseline_result.errors()))
        assert physical_signature(result)
        assert physical_signature(result) == physical_signature(baseline_result)

        # Distinct finishes replace the imported gray appearance without changing mechanics.
        def running_gear_finishes(result):
            finishes = {}
            prefix = cfg.plx_cfg.get_full_model_name() + "."
            for geometry in result.toAgxVisualsMapper().getAddedVisualGeometries():
                name = str(geometry.getName()).removeprefix(prefix)
                if not name.startswith(
                    (
                        "UnderCarriage.",
                        "LeftRoller",
                        "RightRoller",
                        "LeftSprocket",
                        "RightSprocket",
                        "LeftUpperRoller.",
                        "RightUpperRoller.",
                    )
                ):
                    continue
                material = geometry.getShapes()[0].getRenderData().getRenderMaterial()
                color = material.getDiffuseColor()
                finishes[name] = (
                    material.getRoughness(),
                    material.getMetallic(),
                    color.x(),
                    color.y(),
                    color.z(),
                    color.w(),
                )
            return finishes

        finishes = running_gear_finishes(material_asset[2])
        assert len(finishes) > 20
        assert finishes != running_gear_finishes(baseline_result)
        profiles = ((0.8, 0.0), (0.7, 0.45), (0.5, 0.75))
        assert all(any(value[:2] == pytest.approx(profile) for profile in profiles) for value in finishes.values())
        assert all(any(value[:2] == pytest.approx(profile) for value in finishes.values()) for profile in profiles)
    finally:
        baseline_sim.cleanup()


def test_track_shoe_groups_import_separate_link_and_pad_materials(tmp_path):
    model = tmp_path / "shoe.openplx"
    shoe = KOMATSU_EXCAVATOR_CFG.plx_cfg.model_path.parent.parent / "excavator_shoe.obj"
    _stage_read_only_asset(shoe, tmp_path / "shoe.obj")
    _stage_read_only_asset(shoe.parent / "Excavator_shoe.mtl", tmp_path / "Excavator_shoe.mtl")
    model.write_text(
        'import @"shoe.obj" as ShoeMesh\n'
        "Shoe is Physics3D.System:\n"
        "    body is Physics3D.Bodies.RigidBody:\n"
        "        is_dynamic: false\n"
        "        collision is Physics3D.Geometries.Box:\n"
        "            size: {0.1, 0.1, 0.1}\n"
        "        visual is ShoeMesh\n"
    )
    init = agx.AutoInit()
    sim = agxSDK.Simulation()
    try:
        result = agxOpenPLX.load_from_file(
            sim, str(model), agxOpenPLX.OptParams().withModelName("Shoe").withMapVisuals(True)
        )
        assert not list(agxOpenPLX.get_error_strings(result.errors()))
        colors = []
        for geometry in result.toAgxVisualsMapper().getAddedVisualGeometries():
            for shape in geometry.getShapes():
                material = shape.getRenderData().getRenderMaterial()
                color = material.getDiffuseColor()
                colors.append((color.x(), color.y(), color.z()))
        assert any(color == pytest.approx((0.15, 0.125, 0.09)) for color in colors)
        assert any(color == pytest.approx((0.30, 0.27, 0.22)) for color in colors)
    finally:
        sim.cleanup()
        del init


def test_paint_weathering_uses_existing_uvs_and_leaves_unmapped_meshes_plain(material_asset):
    _, _, _, visuals = material_asset
    textured = []
    plain = []
    for name, geometry in visuals.items():
        for shape in geometry.getShapes():
            data = shape.getRenderData()
            material = data.getRenderMaterial()
            if material is None or material.getMetallic() != 0:
                continue
            if material.getRoughness() != pytest.approx(0.70):
                continue
            has_texture = material.hasTextureData(agxCollide.RenderMaterial.DIFFUSE_TEXTURE)
            assert has_texture == bool(len(data.getTexCoordArray())), name
            (textured if has_texture else plain).append(name)
    assert any(name.endswith("Boom.visual_boom-1") for name in textured)
    assert any(name.endswith("Arm.visual_arm-1") for name in textured)
    assert any(name.endswith("Body.visual_Cabin") for name in plain)

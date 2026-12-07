"""Validate WARA lighting, workcell supports, floor blending and markings."""

from itertools import product
from typing import cast

import agx
import agxCollide
import agxOpenPLX
import agxRender
import agxSDK
import pytest

from agxcave.agxenvs.assets.openplx_load import OpenPLXLoad
from agxcave.agxenvs.assets.openplx_load_cfg import OpenPLXLoadCfg
from agxcave.agxtasks.WARA.config.wara_task_cfg import WaraChallengeSceneCfg
from visual_material_utils import ASSETS, load_asset, materials


@pytest.mark.parametrize(
    ("task_id", "environment_map_intensity", "fill_intensity"),
    [
        ("agxcave/Wara-Challenge-Task-Space-v0", 1.0, 4.0),
        ("agxcave/Wara-Challenge-Joint-Space-v0", 1.0, 4.0),
    ],
)
def test_wara_tasks_use_neutral_workshop_lighting(task_id, environment_map_intensity, fill_intensity):
    import agxcave.agxtasks  # noqa: F401 - register tasks
    from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg

    cfg = parse_env_cfg(task_id, headless=True, render_interval=0)
    decorator = cfg.scene.scene_decorator
    assert decorator.sun_color == (1.0, 1.0, 1.0, 1.0)
    assert decorator.sun_direction == (-0.15, 0.15, 1.0)
    assert decorator.sun_intensity == 0.35
    assert decorator.environment_map_intensity == environment_map_intensity
    assert set(decorator.rectangular_lights) == {"ceiling_key", "ceiling_fill"}
    assert decorator.rectangular_lights["ceiling_key"].intensity == 10.0
    assert decorator.rectangular_lights["ceiling_fill"].intensity == fill_intensity
    assert decorator.enable_ssgi and not decorator.enable_ssr
    assert not decorator.enable_bloom and not decorator.enable_fog
    assert decorator.shadow_map_resolution == 2048
    scene = cast(WaraChallengeSceneCfg, cfg.scene)
    assert scene.floor.motion_control == "static"
    assert scene.floor.enable_collisions
    skybox = decorator.sky_box
    assert skybox is not None, "WARA tasks must configure a workshop skybox"
    assert skybox.directory is not None, "Workshop skybox must configure its image directory"
    assert (skybox.directory / f"{skybox.image_name}{skybox.file_type}").is_file()


@pytest.mark.parametrize(
    "task_id",
    [
        "agxcave/Wara-Lift-Part-Easy-Task-Space-v0",
        "agxcave/Wara-Lift-Part-Easy-Joint-Space-v0",
        "agxcave/Wara-Lift-Part-Easy-Policy-v0",
    ],
)
def test_retired_wara_lift_easy_tasks_remain_unregistered(task_id):
    import agxcave.agxtasks  # noqa: F401 - register tasks
    import gymnasium as gym

    assert task_id not in gym.registry


@pytest.mark.parametrize("model", ["WorkshopFloor", "RobotPedestal"])
def test_workshop_supports_are_static_and_have_collision_geometry(model):
    with load_asset("wara_assets/workshop/workshop.openplx", model) as result:
        bodies = list(result.assembly().get().getRigidBodies())
        assert len(bodies) == 1
        body = bodies[0]
        assert body.getMotionControl() != agx.RigidBody.DYNAMICS
        assert list(body.getGeometries())
        assert any(geometry.getEnableCollisions() for geometry in body.getGeometries())
        assert materials(result)


@pytest.mark.parametrize("position", [(0.0, 0.0), (5.0, 0.0)])
def test_workshop_floor_supports_a_falling_object(position: tuple[float, float]):
    init = agx.AutoInit()
    sim = agxSDK.Simulation()
    try:
        result = agxOpenPLX.load_from_file(
            sim,
            str(ASSETS / "wara_assets/workshop/workshop.openplx"),
            agxOpenPLX.OptParams().withModelName("WorkshopFloor"),
        )
        assert not list(agxOpenPLX.get_error_strings(result.errors()))
        sim.add(result.assembly().get())
        ball = agx.RigidBody(agxCollide.Geometry(agxCollide.Sphere(0.05)))
        ball.setPosition(agx.Vec3(position[0], position[1], 0.2))
        sim.add(ball)
        sim.setTimeStep(1.0 / 120.0)
        for _ in range(240):
            sim.stepForward()
        assert ball.getPosition().z() == pytest.approx(0.05, abs=0.002)
        assert ball.getVelocity().length() < 0.01
    finally:
        sim.cleanup()
        del init


def test_reference_pedestal_has_an_open_frame_and_diagonal_mounting_plate():
    with load_asset("wara_assets/workshop/workshop.openplx", "RobotPedestal") as result:
        body = list(result.assembly().get().getRigidBodies())[0]
        geometries = {
            str(geometry.getName()).split(".pedestal.", 1)[1].split(".", 1)[0]: geometry
            for geometry in body.getGeometries()
        }
        assert "column" not in geometries
        legs = [name for name in geometries if name.startswith("leg_") and not name.endswith("_visual")]
        feet = [name for name in geometries if name.startswith("foot_") and not name.endswith("_visual")]
        assert len(legs) == len(feet) == 4
        top = geometries["top_plate"]
        assert 2 * top.getShapes()[0].asBox().getHalfExtents().x() == pytest.approx(0.26)
        assert top.getPosition().z() + top.getShapes()[0].asBox().getHalfExtents().z() == pytest.approx(0)
        for name in ["top_plate", *legs, *feet]:
            direction = geometries[name].getRotation() * agx.Vec3(1, 0, 0)
            assert (direction.x(), direction.y(), direction.z()) == pytest.approx((2**-0.5, 2**-0.5, 0))
        for name in feet:
            geometry = geometries[name]
            half = geometry.getShapes()[0].asBox().getHalfExtents()
            assert 2 * half.x() == pytest.approx(0.065)
            assert geometry.getPosition().z() - half.z() == pytest.approx(-0.298297)


def test_warning_tape_is_visual_only_and_floor_has_no_aggregate_texture():
    with load_asset("wara_assets/workshop/workshop.openplx", "WorkshopFloor") as result:
        body = list(result.assembly().get().getRigidBodies())[0]
        # Painted floor markings must not introduce contact edges or raised obstacles.
        assert sum(geometry.getEnableCollisions() for geometry in body.getGeometries()) == 1
        visuals = list(result.toAgxVisualsMapper().getAddedVisualGeometries())
        for color in ("red", "white", "green"):
            tape = [geometry for geometry in visuals if f".tape_{color}" in str(geometry.getName())]
            assert len(tape) == 1
            assert not tape[0].getEnableCollisions()
        floor = [geometry for geometry in visuals if ".visual" in str(geometry.getName())][0]
        material = floor.getShapes()[0].getRenderData().getRenderMaterial()
        assert not material.hasTextureData(agxCollide.RenderMaterial.DIFFUSE_TEXTURE)
        assert not material.hasTexturePath(agxCollide.RenderMaterial.DIFFUSE_TEXTURE)


def test_floor_perimeter_uses_a_blend_mask_without_overlapping_near_floor():
    from PIL import Image

    with load_asset("wara_assets/workshop/workshop.openplx", "WorkshopFloor") as result:
        visuals = list(result.toAgxVisualsMapper().getAddedVisualGeometries())
        edges = [geometry for geometry in visuals if ".floor_edge." in str(geometry.getName())]
        assert len(edges) == 1
        assert not edges[0].getEnableCollisions()
        material = edges[0].getShapes()[0].getRenderData().getRenderMaterial()
        assert material.getTransparency() == pytest.approx(0.02)
        assert material.hasTextureData(agxCollide.RenderMaterial.DIFFUSE_TEXTURE)
        with Image.open(ASSETS / "wara_assets/workshop/floor_edge_alpha.png") as mask:
            assert mask.getpixel((mask.width // 2, mask.height // 2)) == 255
            assert mask.getpixel((0, 0)) == 0


def test_warning_tape_runs_only_behind_robot_and_outside_left_screens():
    with load_asset("wara_assets/workshop/workshop.openplx", "WorkshopFloor") as result:
        visuals = list(result.toAgxVisualsMapper().getAddedVisualGeometries())
        for geometry in visuals:
            name = str(geometry.getName())
            if ".tape_" not in name:
                continue
            vertices = geometry.getShapes()[0].getRenderData().getVertexArray()
            assert len(vertices) > 0
            for point in vertices:
                if ".tape_green." in name:
                    # The left branch has no green backing strip.
                    assert -0.366 < point.x() < -0.339
                    assert -1.401 < point.y() < 1.001
                else:
                    rear = -0.421 < point.x() < -0.369
                    left = 1.029 < point.y() < 1.081
                    assert rear or left


def test_pedestal_edge_wear_uses_pbr_maps_without_changing_frame_dimensions():
    from PIL import Image

    with load_asset("wara_assets/workshop/workshop.openplx", "RobotPedestal") as result:
        body = list(result.assembly().get().getRigidBodies())[0]
        physics = {
            str(geometry.getName()).split(".pedestal.", 1)[1]: geometry
            for geometry in body.getGeometries()
            if geometry.getEnableCollisions()
        }
        visuals = list(result.toAgxVisualsMapper().getAddedVisualGeometries())
        assert len(physics) == len(visuals) == 13
        for geometry in visuals:
            name = str(geometry.getName()).split(".pedestal.", 1)[1].split("_visual.", 1)[0]
            shape = geometry.getShapes()[0]
            data = shape.getRenderData()
            assert len(data.getTexCoordArray()) > 0
            # Imported mesh transforms are baked into vertices: compare actual
            # world extents against the original collision box, not frame rotations.
            half = physics[name].getShapes()[0].asBox().getHalfExtents()
            physical_points = [
                agx.Vec3(x * half.x(), y * half.y(), z * half.z()) * physics[name].getTransform()
                for x, y, z in product((-1, 1), repeat=3)
            ]
            visual_points = [
                agx.Vec3(point.x(), point.y(), point.z()) * geometry.getTransform() for point in data.getVertexArray()
            ]
            for getter in (agx.Vec3.x, agx.Vec3.y, agx.Vec3.z):
                assert min(map(getter, visual_points)) == pytest.approx(min(map(getter, physical_points)), abs=1e-6)
                assert max(map(getter, visual_points)) == pytest.approx(max(map(getter, physical_points)), abs=1e-6)
            material = data.getRenderMaterial()
            for texture in (
                agxCollide.RenderMaterial.DIFFUSE_TEXTURE,
                agxCollide.RenderMaterial.ROUGHNESS_TEXTURE,
                agxCollide.RenderMaterial.METALLIC_TEXTURE,
            ):
                assert material.hasTextureData(texture)
    folder = ASSETS / "wara_assets/workshop"
    with Image.open(folder / "pedestal_roughness.png") as roughness:
        assert cast(float, roughness.getpixel((0, roughness.height // 2))) < cast(
            float, roughness.getpixel((roughness.width // 2, roughness.height // 2))
        )
    with Image.open(folder / "pedestal_metallic.png") as metallic:
        assert cast(float, metallic.getpixel((0, metallic.height // 2))) > cast(
            float, metallic.getpixel((metallic.width // 2, metallic.height // 2))
        )


def test_authored_floor_fade_uses_alpha_blending(application):
    result, _ = OpenPLXLoad(
        OpenPLXLoadCfg(
            namespace=None,
            model_path=ASSETS / "wara_assets/workshop/workshop.openplx",
            model_name="WorkshopFloor",
        )
    ).load()
    visuals = list(result.toAgxVisualsMapper().getAddedVisualGeometries())
    for name, expected in ((".floor_edge.", agxRender.BlendMode.ALPHA), (".visual.", agxRender.BlendMode.OPAQUE)):
        matching = [geometry for geometry in visuals if name in str(geometry.getName())]
        assert matching, name
        assert all(agxRender.getBlendMode(agxRender.findVisual(geometry)) == expected for geometry in matching)

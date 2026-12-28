import math
import weakref

import agx
import agxCollide
import agxRender
import numpy as np
import pytest

from agxcave.agxenvs.assets import ASSETS_DIR, BoxRigidBodyCfg
from agxcave.agxenvs.relaxation_cfg import RelaxationCfg, ResetRelaxationCfg
from agxcave.agxenvs.scene import InteractiveScene, InteractiveSceneCfg, SceneDecoratorCfg
from agxcave.agxenvs.scene.gravity_cfg import UniformGravityFieldCfg
from agxcave.agxenvs.sensors import AssetCamera, AssetCameraCfg, CameraCfg, OpenPLXCamera, SensorAnchorCfg
from agxcave.agxenvs.sim import SimulationCfg, SimulationContext
from agxcave.agxenvs.utils.cleanup import CleanupStack
from agxcave.agxenvs.utils.configclass import configclass

from camera_output_utils import TEST_CAMERA_CFG

BASIC_CAMERA_CFG = TEST_CAMERA_CFG.replace(
    plx_cfg=TEST_CAMERA_CFG.plx_cfg.replace(
        namespace="AGXCaveCameras.Variants",
        model_path=ASSETS_DIR / "cameras/Variants/BasicCamera.openplx",
        model_name="Camera",
        additional_bundle_paths=(),
    )
)


@pytest.mark.parametrize(
    ("source_type", "with_body"),
    [
        ("world", False),
        ("body", True),
        pytest.param("observer", True, id="observer-with-body"),
        pytest.param("observer", False, id="observer-without-body"),
    ],
)
def test_camera_uses_anchor_pose(simulation, source_type, with_body):
    body = None
    observer = None
    source_name = None
    source_transform = agx.AffineMatrix4x4()
    if with_body:
        body = agx.RigidBody("camera_body")
        body.setMotionControl(agx.RigidBody.KINEMATICS)
        body.setRotation(agx.Quat(0.5, agx.Vec3(0, 0, 1)))
        body.setPosition(3, 2, 1)
        simulation.add(body)
        source_name = body.getName()
        source_transform = body.getTransform()

    if source_type == "observer":
        mount_transform = agx.AffineMatrix4x4(agx.Quat(0.3, agx.Vec3(1, 0, 0)), agx.Vec3(0, 0, 2))
        observer = agx.ObserverFrame("camera_mount", body, mount_transform)
        simulation.add(observer)
        source_name = observer.getName()
        source_transform = mount_transform * source_transform

    offset = (0.1, 0.2, 0.3)
    rotation = (math.pi / 2, (0, 0, 1))
    with CleanupStack() as cleanup:
        sensor = OpenPLXCamera(
            TEST_CAMERA_CFG.replace(
                anchor=SensorAnchorCfg(
                    source_type=source_type, source_name=source_name, sensor_offset=offset, sensor_rotation=rotation
                ),
            )
        )
        cleanup.callback(sensor.close)

        connector = sensor._connector_observer_frame
        anchor_transform = agx.AffineMatrix4x4(agx.Quat(rotation[0], agx.Vec3(*rotation[1])), agx.Vec3(*offset))
        anchor_world = anchor_transform * source_transform
        assert agx.equivalent(connector.getTransform(), anchor_world)

        if body is not None:
            body.setVelocity(agx.Vec3(0.1, -0.2, 0.05))
        for _ in range(10):
            simulation.stepForward()
        current_anchor = sensor._anchor.observer_frame.getTransform()
        if body is not None:
            assert (current_anchor.getTranslate() - anchor_world.getTranslate()).length() > 0
        else:
            assert agx.equivalent(current_anchor, anchor_world)
        assert agx.equivalent(connector.getTransform(), current_anchor, 1e-3)

        if observer is not None:
            observer.setLocalTransform(agx.AffineMatrix4x4(agx.Quat(0.7, agx.Vec3(0, 1, 0)), agx.Vec3(1, 0, 3)))
            assert agx.equivalent(
                sensor._anchor.observer_frame.getTransform(),
                anchor_transform * observer.getTransform(),
            )
            sensor.reset()
            assert agx.equivalent(connector.getTransform(), current_anchor)


@pytest.mark.parametrize("angular_speed", [0.0, 2.0], ids=["translating", "rotating"])
def test_camera_matches_moving_parent_on_attachment(simulation, angular_speed):
    simulation.setUniformGravity(agx.Vec3())
    with CleanupStack() as cleanup:
        parent = agx.RigidBody("parent")
        simulation.add(parent)
        cleanup.callback(simulation.remove, parent)
        velocity = agx.Vec3(1, 0, 0)
        parent.setVelocity(velocity)
        parent.setAngularVelocity(agx.Vec3(0, 0, angular_speed))

        anchor = SensorAnchorCfg(source_type="body", source_name="parent", sensor_offset=(0.5, 0, 0))
        sensor = AssetCamera(AssetCameraCfg(anchor=anchor))
        cleanup.callback(sensor.close)
        camera = sensor._internal_camera
        assert agx.equivalent(camera._camera_body.getAngularVelocity(), parent.getAngularVelocity())
        assert agx.equivalent(camera._connector_observer_frame.getVelocity(), agx.Vec3(1, 0.5 * angular_speed, 0))

        if angular_speed == 0:
            simulation.stepForward()
            assert agx.equivalent(parent.getVelocity(), velocity)
            assert agx.equivalent(camera._camera_body.getVelocity(), velocity)


@pytest.mark.parametrize("camera_cfg", [TEST_CAMERA_CFG, AssetCameraCfg()], ids=["openplx", "asset"])
@pytest.mark.parametrize("relax", [False, True])
def test_camera_follows_parent_reset_before_first_physics_step(sim_ctx, camera_cfg, relax):
    anchor = SensorAnchorCfg(source_type="body", source_name="parent", sensor_offset=(0.5, 0, 0))

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        parent: BoxRigidBodyCfg = BoxRigidBodyCfg(name="parent", size=(0.1, 0.1, 0.1), relaxation=RelaxationCfg())
        camera: CameraCfg = camera_cfg.replace(anchor=anchor)

    cfg = SceneCfg(
        gravity=UniformGravityFieldCfg(z=0.0),
        reset_relaxation=ResetRelaxationCfg(enabled=relax, max_steps=1, stable_steps=1),
    )
    with CleanupStack() as cleanup:
        scene = InteractiveScene(cfg, sim_ctx)
        cleanup.callback(scene.close)
        parent = scene.rigid_bodies["parent"].body
        sensor = scene.sensors["camera"]
        camera = sensor._internal_camera if isinstance(sensor, AssetCamera) else sensor
        assert isinstance(camera, OpenPLXCamera)
        connector = camera._connector_observer_frame
        body = connector.getRigidBody()
        assert body is not None
        scene.reset()

        # Reset events may teleport the parent after the scene has reset its sensors.
        parent.setPosition(1, 2, 3)
        parent.setRotation(agx.Quat(math.pi / 2, agx.Vec3.Z_AXIS()))
        pose = parent.getTransform()
        body.setVelocity(agx.Vec3(3, 0, 0))
        body.setAngularVelocity(agx.Vec3(0, 1, 0))
        result = scene.post_reset_relaxation()
        assert result.steps == int(relax)
        assert agx.equivalent(connector.getTransform(), camera._anchor.observer_frame.getTransform())
        if not relax:
            sim_ctx.step()
        assert agx.equivalent(parent.getTransform(), pose)
        assert parent.getVelocity().length() < 1e-8
        assert parent.getAngularVelocity().length() < 1e-8

        parent.setVelocity(agx.Vec3(1, 2, 3))
        parent.setAngularVelocity(agx.Vec3(0, 0, 2))
        sensor.reset()
        assert agx.equivalent(body.getAngularVelocity(), parent.getAngularVelocity())
        assert agx.equivalent(connector.getVelocity(), agx.Vec3(0, 2, 3))


def test_camera_reports_configured_outputs_before_rendering(sim_ctx):
    output_names = ("color_output", "depth_output", "stereo_depth_output")
    with CleanupStack() as cleanup:
        camera = OpenPLXCamera(TEST_CAMERA_CFG.replace(output_names=output_names))
        cleanup.callback(camera.close)
        assert camera.output_names == output_names
        assert camera.data == dict.fromkeys(output_names)
        for output_name, channel_count in zip(output_names, (3, 1, 1), strict=True):
            resolution = camera.get_resolution(output_name)
            assert (resolution.x(), resolution.y()) == (64, 32)
            assert camera.get_channel_count(output_name) == channel_count
            assert camera.get_channel_type(output_name) is (np.uint8 if channel_count == 3 else np.float32)


def test_camera_close_releases_openplx_load_result(sim_ctx):
    with CleanupStack() as cleanup:
        camera = OpenPLXCamera(TEST_CAMERA_CFG)
        cleanup.callback(camera.close)
        assert camera._load_result is not None
        result_ref = weakref.ref(camera._load_result)
        assert camera.data == {"color_output": None}

    assert result_ref() is None
    camera.close()


def test_basic_camera_has_square_pixels(sim_ctx):
    with CleanupStack() as cleanup:
        camera = OpenPLXCamera(BASIC_CAMERA_CFG)
        cleanup.callback(camera.close)
        assert camera._load_result is not None
        scene = camera._load_result.scene()
        assert scene is not None
        resolution = camera.get_resolution("color_output")
        pixel_width = scene.getNumber("logic.sensor.width") / resolution.x()
        pixel_height = scene.getNumber("logic.sensor.height") / resolution.y()
        assert pixel_width == pytest.approx(pixel_height)


def _camera_context(cleanup: CleanupStack, *, with_excavator_sky: bool = False) -> SimulationContext:
    context = SimulationContext(SimulationCfg(dt=1 / 60, headless=True, render_interval=1), agx_args=None)
    cleanup.callback(context.close)
    if with_excavator_sky:
        from agxcave.agxtasks.excavator.scene_cfg import ExcavatorSceneCfg

        sky = ExcavatorSceneCfg().scene_decorator.sky_box
        assert sky is not None
        sky.class_type(sky)
        cleanup.callback(agxRender.removeEnvironmentMap)

    # Direct camera tests bypass InteractiveScene, so a previous task's sky can look like part of the target.
    defaults = SceneDecoratorCfg()
    decorator = defaults.class_type(defaults)
    cleanup.callback(decorator.close)
    return context


@pytest.mark.requires_gpu
@pytest.mark.parametrize(
    ("cfg", "with_excavator_sky"),
    [
        pytest.param(BASIC_CAMERA_CFG, False, id="openplx"),
        pytest.param(AssetCameraCfg(asset_name="basic"), False, id="asset"),
        pytest.param(BASIC_CAMERA_CFG, True, id="after-excavator"),
    ],
)
def test_camera_reads_named_color_frame(cfg, with_excavator_sky):
    with CleanupStack() as cleanup:
        context = _camera_context(cleanup, with_excavator_sky=with_excavator_sky)
        camera = cfg.class_type(cfg)
        cleanup.callback(camera.close)
        target = agxCollide.Geometry(agxCollide.Box(0.5, 0.5, 0.5))
        target.setPosition(agx.Vec3(2.0, 0.0, 0.0))
        context.sim.add(target)
        agxRender.setBaseColor(agxRender.createVisual(target), agx.Color.Red().asVec4f())

        frame = None
        for _ in range(10):
            context.step(render=True)
            camera.update(context.dt)
            frame = camera.data["color_output"]
            if frame is not None:
                break

        assert frame is not None
        assert frame.shape == (480, 640, 3)
        assert frame.dtype == np.uint8
        red, green, blue = frame.transpose(2, 0, 1)
        target_mask = red > np.maximum(green, blue)
        assert target_mask[240, 320]
        width = np.count_nonzero(target_mask[240, :])
        height = np.count_nonzero(target_mask[:, 320])
        assert 0 < width < frame.shape[1]
        assert 0 < height < frame.shape[0]
        # Check that the sensor size and resolution have similar aspect ratio.
        assert width == pytest.approx(height, abs=2)


@pytest.mark.requires_gpu
@pytest.mark.parametrize("depth_name", ["depth_output", "stereo_depth_output"])
def test_camera_renders_color_and_depth_grid(depth_name):
    with CleanupStack() as cleanup:
        context = _camera_context(cleanup)
        camera = OpenPLXCamera(TEST_CAMERA_CFG.replace(output_names=("color_output", depth_name)))
        cleanup.callback(camera.close)
        # Looking along +X, the upper left quadrant is +Y, +Z.
        distances = np.array([[0.5, 0.6], [0.7, 0.8]])
        colors = np.array([[[1, 0, 0], [0, 1, 0]], [[0, 0, 1], [1, 1, 1]]])
        boxes = []
        for row, col in np.ndindex(2, 2):
            box = agxCollide.Geometry(agxCollide.Box(1, 1, 1))
            box.setPosition(agx.Vec3(1 + distances[row, col], 1 - 2 * col, 1 - 2 * row))
            context.sim.add(box)
            color = agx.Vec4f(*colors[row, col].tolist(), 1.0)
            agxRender.setBaseColor(agxRender.createVisual(box), color)
            boxes.append(box)

        # Sample a 4x2 grid. Depth measures range along each pixel's ray.
        # The 4 mm wide sensor has square pixels and a 1.88 mm lens.
        y, x = np.mgrid[8:32:16, 8:64:16]
        focal_pixels = 1.88 * 64 / 4
        ray_length = np.sqrt(1 + ((x + 0.5 - 32) ** 2 + (y + 0.5 - 16) ** 2) / focal_pixels**2)
        expected_depth = distances.repeat(2, axis=1) * ray_length
        retained = None
        for _ in range(30):
            context.step(render=True)
            camera.update(context.dt)
            sample = camera.data
            rgb, depth = sample["color_output"], sample[depth_name]
            if rgb is None or depth is None:
                continue
            if retained is None:
                assert rgb.shape == (32, 64, 3)
                assert depth.shape == (32, 64, 1)
                assert rgb.dtype == np.uint8
                assert depth.dtype == np.float32
                np.testing.assert_array_equal(rgb[y, x] > 100, colors.repeat(2, axis=1))
                np.testing.assert_allclose(depth[y, x, 0], expected_depth, atol=1e-4)
                retained = rgb, depth, rgb.copy(), depth.copy()
                # Move the red box in front of the entire grid.
                boxes[0].setPosition(agx.Vec3(1.4, 0, 0))
                continue

            old_rgb, old_depth, rgb_copy, depth_copy = retained
            np.testing.assert_array_equal(old_rgb, rgb_copy)
            np.testing.assert_array_equal(old_depth, depth_copy)
            if np.all(rgb[y, x, 0] > 100) and np.allclose(depth[y, x, 0], 0.4 * ray_length, atol=1e-4):
                break
        else:
            pytest.fail(f"Did not receive both grid and moved-target frames for {depth_name}")


@pytest.mark.parametrize("names", [(), ("color_output", "color_output")], ids=["empty", "duplicate"])
def test_camera_requires_distinct_output_names(names):
    with pytest.raises(ValueError, match="one or more distinct"):
        TEST_CAMERA_CFG.replace(output_names=names).validate()


def test_camera_rejects_unknown_output(sim_ctx):
    cfg = TEST_CAMERA_CFG.replace(output_names=("color_output", "missing"))
    with CleanupStack() as cleanup, pytest.raises(RuntimeError, match="Could not find camera output 'missing'"):
        camera = OpenPLXCamera(cfg)
        cleanup.callback(camera.close)


def test_camera_rejects_unknown_signal_interface(sim_ctx):
    cfg = TEST_CAMERA_CFG.replace(plx_cfg=TEST_CAMERA_CFG.plx_cfg.replace(signal_interface_name="missing"))
    with CleanupStack() as cleanup, pytest.raises(RuntimeError, match="Cannot find camera signal interface 'missing'"):
        camera = OpenPLXCamera(cfg)
        cleanup.callback(camera.close)


def test_camera_rejects_incorrect_namespace(sim_ctx):
    cfg = TEST_CAMERA_CFG.replace(plx_cfg=TEST_CAMERA_CFG.plx_cfg.replace(namespace="wrong"))
    with CleanupStack() as cleanup, pytest.raises(ValueError, match="does not match loaded namespace"):
        camera = OpenPLXCamera(cfg)
        cleanup.callback(camera.close)


def test_failed_asset_camera_skips_mount_on_signal_error(sim_ctx, monkeypatch):
    def reject_signals(self, load_result):
        raise RuntimeError("signal setup failed")

    def unexpected_mount(self, assembly):
        pytest.fail("Camera attached before signal validation")

    monkeypatch.setattr(OpenPLXCamera, "_initialize_signals", reject_signals)
    monkeypatch.setattr(OpenPLXCamera, "_attach_to_mount", unexpected_mount)
    cfg = AssetCameraCfg(anchor=SensorAnchorCfg(debug_vis=True))
    with CleanupStack() as cleanup, pytest.raises(RuntimeError, match="signal setup failed"):
        camera = AssetCamera(cfg)
        cleanup.callback(camera.close)


def test_vertical_fov_trait_sets_lens_focal_length(sim_ctx):
    cfg = TEST_CAMERA_CFG.plx_cfg.replace(
        namespace="AGXCaveCameras.Examples",
        model_name="ExampleCamera60Fov",
        model_path=ASSETS_DIR / "cameras/Examples/BasicCamera60Fov.openplx",
        additional_bundle_paths=(),
    )
    result, _ = cfg.class_type(cfg).load()
    scene = result.scene()
    assert scene is not None
    logic = scene.getObject("logic")
    assert logic is not None
    vertical_fov = 2 * math.atan(logic.sensor().height() / (2 * logic.lens().focal_length()))
    assert math.degrees(vertical_fov) == pytest.approx(60)


@pytest.mark.parametrize(
    "mount, resolution",
    [("fixed_camera_above", (309, 258)), ("wrist_mounted_camera", (512, 288)), ("bucket_camera", (640, 480))],
)
def test_task_camera_outputs(sim_ctx, mount, resolution):
    from agxcave.agxtasks.WARA.config.wara_task_cfg import WaraChallengeSceneCfg
    from agxcave.agxtasks.excavator.rock_capturing.config.rock_capturing_vision_cfg import RockCapturingVisionSceneCfg

    wara = WaraChallengeSceneCfg()
    configs = {
        "fixed_camera_above": wara.fixed_camera_above,
        "wrist_mounted_camera": wara.wrist_mounted_camera,
        "bucket_camera": RockCapturingVisionSceneCfg().bucket_camera,
    }
    # Isolate the task's camera model from its robot-mounted observer frame.
    with CleanupStack() as cleanup:
        camera = OpenPLXCamera(configs[mount].replace(anchor=SensorAnchorCfg()))
        cleanup.callback(camera.close)
        assert camera.output_names == ("color_output",)
        assert camera.get_resolution("color_output") == agx.Vec2i(*resolution)
        assert camera.get_channel_count("color_output") == 3
        assert camera.get_channel_type("color_output") is np.uint8


def test_wara_overhead_camera_capture_and_calibration(sim_ctx):
    from agxcave.agxtasks.WARA.config.wara_task_cfg import WaraChallengeSceneCfg

    cfg = WaraChallengeSceneCfg().fixed_camera_above
    with CleanupStack() as cleanup:
        camera = OpenPLXCamera(cfg)
        cleanup.callback(camera.close)
        assert camera._load_result is not None
        scene = camera._load_result.scene()
        assert scene is not None
        assert scene.getNumber("logic.color_output.framerate") == 10.0
        assert scene.getNumber("logic.stereo_depth_output.framerate") == 0.0
        assert scene.getNumber("logic.sensor.horizontal_resolution") == 309
        assert scene.getNumber("logic.sensor.vertical_resolution") == 258

        # The PLB-522 mounts at the rear of its housing. Check the lens in world coordinates.
        body = camera._connector_observer_frame.getRigidBody()
        assert body is not None
        lens = agx.Vec3(*(scene.getNumber(f"body.logic_connector.position.{axis}") for axis in "xyz"))
        optical_center = body.getFrame().transformPointToWorld(lens)
        assert tuple(optical_center) == pytest.approx((0.74252, 0.39614, 1.49402), abs=1e-6)

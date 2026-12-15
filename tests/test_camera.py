import math
import weakref

import agx
import agxCollide
import agxRender
import numpy as np
import pytest

from agxcave.agxenvs.assets import ASSETS_DIR
from agxcave.agxenvs.sensors import OpenPLXCamera, SensorAnchorCfg
from agxcave.agxenvs.sim import SimulationCfg, SimulationContext
from agxcave.agxenvs.utils.cleanup import CleanupStack

from camera_output_utils import TEST_CAMERA_CFG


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


def test_camera_reports_configured_outputs_before_rendering(sim_ctx):
    output_names = ("color_output", "depth_output", "stereo_depth_output")
    camera = OpenPLXCamera(TEST_CAMERA_CFG.replace(output_names=output_names))
    assert camera.output_names == output_names
    assert camera.data == dict.fromkeys(output_names)
    for output_name, channel_count in zip(output_names, (3, 1, 1), strict=True):
        resolution = camera.get_resolution(output_name)
        assert (resolution.x(), resolution.y()) == (4, 3)
        assert camera.get_channel_count(output_name) == channel_count


def test_camera_close_releases_openplx_load_result(sim_ctx):
    camera = OpenPLXCamera(TEST_CAMERA_CFG)
    assert camera._load_result is not None
    result_ref = weakref.ref(camera._load_result)
    assert camera.data == {"color_output": None}

    camera.close()

    assert result_ref() is None
    camera.close()


@pytest.mark.requires_gpu
def test_camera_reads_named_color_frame():
    context = SimulationContext(SimulationCfg(dt=1 / 60, headless=True, render_interval=1), agx_args=None)
    try:
        camera = OpenPLXCamera(
            TEST_CAMERA_CFG.replace(
                plx_cfg=TEST_CAMERA_CFG.plx_cfg.replace(
                    namespace="AGXCaveCameras.Variants",
                    model_path=ASSETS_DIR / "cameras/Variants/BasicCamera.openplx",
                    model_name="BasicCamera",
                    additional_bundle_paths=(),
                )
            )
        )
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
        assert frame.shape == (240, 320, 3)
        assert frame.dtype == np.uint8
        red, green, blue = frame[120, 160]
        assert red > max(green, blue)
    finally:
        context.close()

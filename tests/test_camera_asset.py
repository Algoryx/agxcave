import agx
import pytest

from agxcave.agxenvs.sensors import AssetCamera, AssetCameraCfg, SensorAnchorCfg
from agxcave.agxenvs.sensors.sensor_anchor import SensorAnchor
from agxcave.agxenvs.utils.cleanup import CleanupStack


@pytest.mark.parametrize("source_type", ["world", "body", "observer"])
def test_basic_asset_camera_shares_one_aligned_anchor(simulation, source_type):
    source_name = None
    if source_type != "world":
        body = agx.RigidBody("camera_parent")
        body.setPosition(3, 2, 1)
        simulation.add(body)
        source_name = body.getName()
        if source_type == "observer":
            source_name = "camera_mount"
            simulation.add(agx.ObserverFrame(source_name, body, agx.AffineMatrix4x4(agx.Quat(), agx.Vec3(0, 0, 2))))

    # Sensor anchors are unnamed, so track their construction through the configured class.
    anchors = []

    class RecordingAnchor(SensorAnchor):
        def __init__(self, cfg):
            super().__init__(cfg)
            anchors.append(self)

    cfg = AssetCameraCfg(
        anchor=SensorAnchorCfg(
            class_type=RecordingAnchor,
            source_type=source_type,
            source_name=source_name,
            sensor_offset=(1.0, 2.0, 3.0),
            sensor_rotation=(0.7, (0.0, 1.0, 0.0)),
        )
    )
    with CleanupStack() as cleanup:
        camera = cfg.class_type(cfg)
        cleanup.callback(camera.close)
        assert isinstance(camera, AssetCamera)
        assert camera.output_names == ("color_output",)
        assert camera.get_resolution("color_output") == agx.Vec2i(640, 480)
        assert anchors == [camera._anchor]
        assert camera._anchor is camera._internal_camera._anchor
        connector = camera._internal_camera._connector_observer_frame
        assert agx.equivalent(connector.getTransform(), camera._anchor.observer_frame.getTransform())


@pytest.mark.parametrize("asset_name", ["SICK PLB-521", "SICK PLB-522"])
def test_sick_asset_camera_outputs(sim_ctx, asset_name):
    cfg = AssetCameraCfg(asset_name=asset_name)
    with CleanupStack() as cleanup:
        camera = cfg.class_type(cfg)
        cleanup.callback(camera.close)
        assert isinstance(camera, AssetCamera)
        assert camera.output_names == ("color_output", "stereo_depth_output")
        for name in camera.output_names:
            assert camera.get_resolution(name) == agx.Vec2i(2472, 2064)
        assert camera.get_channel_count("color_output") == 3
        assert camera.get_channel_count("stereo_depth_output") == 1

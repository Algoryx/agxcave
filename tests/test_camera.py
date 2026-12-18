import math

import agx
import pytest

from agxcave.agxenvs.sensors import CameraSensor, CameraSensorCfg, SensorAnchorCfg
from agxcave.agxenvs.utils.cleanup import CleanupStack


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
        sensor = CameraSensor(
            CameraSensorCfg(
                anchor=SensorAnchorCfg(
                    source_type=source_type, source_name=source_name, sensor_offset=offset, sensor_rotation=rotation
                ),
                show_in_viewer=False,
            )
        )
        cleanup.callback(sensor.close)

        _ = sensor.data  # Create the native camera on first access.
        frame = sensor.camera.getFrame()
        assert frame is not None
        anchor_transform = agx.AffineMatrix4x4(agx.Quat(rotation[0], agx.Vec3(*rotation[1])), agx.Vec3(*offset))
        anchor_world = anchor_transform * source_transform
        assert agx.equivalent(frame.getMatrix(), anchor_world)

        if body is not None:
            translation = agx.Vec3(1, -2, 0.5)
            body.setPosition(body.getPosition() + translation)
            assert tuple(frame.transformPointToWorld(agx.Vec3())) == pytest.approx(
                tuple(anchor_world.getTranslate() + translation)
            )

        if observer is not None:
            observer.setLocalTransform(agx.AffineMatrix4x4(agx.Quat(0.7, agx.Vec3(0, 1, 0)), agx.Vec3(1, 0, 3)))
            assert agx.equivalent(frame.getMatrix(), anchor_transform * observer.getTransform())

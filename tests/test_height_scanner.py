import numpy as np
import pytest

import agx
import agxCollide

from agxcave.agxenvs.sensors import HeightScanner, HeightScannerCfg, SensorAnchorCfg
from agxcave.agxenvs.terrains.terrain_model import set_heightfield_heights
from agxcave.agxenvs.utils.cleanup import CleanupStack


def _add_height_field(simulation, name: str) -> agxCollide.HeightField:
    height_field = agxCollide.HeightField(3, 2, 2.0, 1.0)
    heights = agx.RealVector()
    for height in (0.0, 2.0, 4.0, 1.0, 3.0, 5.0):
        heights.append(height)
    height_field.setHeights(heights, False)

    geometry = agxCollide.Geometry(height_field)
    geometry.setName(name)
    simulation.add(geometry)
    return height_field


def test_height_scanner_eagerly_initializes_height_field_and_interpolator(simulation):
    height_field = _add_height_field(simulation, "height_field")

    with CleanupStack() as cleanup:
        scanner = HeightScanner(
            HeightScannerCfg(
                height_field_geometry_name="height_field",
                size=(1.0, 1.0),
                shape=(2, 2),
                update_terrain_heights_every="reset",
            )
        )
        cleanup.callback(scanner.close)

        assert scanner._height_field.getResolutionX() == height_field.getResolutionX()
        assert scanner._height_field.getResolutionY() == height_field.getResolutionY()
        np.testing.assert_array_equal(
            scanner._terrain_heights,
            np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]]),
        )
        assert scanner._interpolator.values is scanner._terrain_heights


@pytest.mark.parametrize("refresh_policy", ["reset", "step"])
def test_height_scanner_reset_eagerly_refreshes_interpolator_values(simulation, refresh_policy):
    height_field = _add_height_field(simulation, "reset_height_field")
    with CleanupStack() as cleanup:
        scanner = HeightScanner(
            HeightScannerCfg(
                height_field_geometry_name="reset_height_field",
                anchor=SensorAnchorCfg(source_type="world"),
                size=(1.0, 1.0),
                shape=(2, 2),
                update_terrain_heights_every=refresh_policy,
            )
        )
        cleanup.callback(scanner.close)

        height_field.setHeight(2, 1, 42.0)
        scanner.reset()

        assert scanner._terrain_heights[2, 1] == 42.0
        assert scanner._interpolator.values is scanner._terrain_heights


def test_height_scanner_step_refreshes_before_scanning(simulation):
    height_field = _add_height_field(simulation, "step_height_field")
    with CleanupStack() as cleanup:
        scanner = HeightScanner(
            HeightScannerCfg(
                height_field_geometry_name="step_height_field",
                anchor=SensorAnchorCfg(source_type="world"),
                size=(1.0, 1.0),
                shape=(2, 2),
                update_terrain_heights_every="step",
            )
        )
        cleanup.callback(scanner.close)

        height_field.setHeight(2, 1, 42.0)
        _ = scanner.data

        assert scanner._terrain_heights[2, 1] == 42.0
        assert scanner._interpolator.values is scanner._terrain_heights


@pytest.mark.parametrize("period", [0.0, 0.1])
def test_height_scanner_respects_sampling_period_and_reset(simulation, period):
    height_field = _add_height_field(simulation, "timed_height_field")
    with CleanupStack() as cleanup:
        scanner = HeightScanner(
            HeightScannerCfg(
                height_field_geometry_name="timed_height_field",
                anchor=SensorAnchorCfg(source_type="world"),
                size=(1.0, 1.0),
                shape=(2, 2),
                update_period=period,
            )
        )
        cleanup.callback(scanner.close)
        initial = scanner.data.copy()
        set_heightfield_heights(height_field, np.full((3, 2), 42.0))
        np.testing.assert_array_equal(scanner.data, initial)
        scanner.update(0.02)
        np.testing.assert_array_equal(scanner.data, np.full((2, 2), 42.0) if period == 0.0 else initial)
        scanner.update(0.08)
        assert scanner.get_height_from_point(np.zeros(2)) == pytest.approx(42.0)
        np.testing.assert_allclose(scanner.data, 42.0)

        set_heightfield_heights(height_field, np.full((3, 2), 43.0))
        scanner.reset()
        np.testing.assert_allclose(scanner.data, 43.0)


def test_height_scanner_scans_known_height_field_coordinates(simulation):
    _add_height_field(simulation, "scan_height_field")
    with CleanupStack() as cleanup:
        scanner = HeightScanner(
            HeightScannerCfg(
                height_field_geometry_name="scan_height_field",
                anchor=SensorAnchorCfg(source_type="world"),
                size=(2.0, 1.0),
                shape=(3, 2),
                update_terrain_heights_every="reset",
            )
        )
        cleanup.callback(scanner.close)

        points = scanner.grid_points_world(0.0, agx.Vec3())
        heights = scanner.scan_cached_heights(points)

        np.testing.assert_array_equal(
            points,
            np.array(
                [
                    [1.0, 0.5],
                    [1.0, -0.5],
                    [0.0, 0.5],
                    [0.0, -0.5],
                    [-1.0, 0.5],
                    [-1.0, -0.5],
                ]
            ),
        )
        np.testing.assert_array_equal(
            heights,
            np.array(
                [
                    [5.0, 4.0],
                    [3.0, 2.0],
                    [1.0, 0.0],
                ]
            ),
        )


def test_height_scanner_creates_body_attached_scanner_frame(simulation):
    _add_height_field(simulation, "body_height_field")
    body = agx.RigidBody("scanner_body")
    simulation.add(body)

    with CleanupStack() as cleanup:
        scanner = HeightScanner(
            HeightScannerCfg(
                height_field_geometry_name="body_height_field",
                anchor=SensorAnchorCfg(
                    source_type="body",
                    source_name="scanner_body",
                    sensor_offset=(0.5, -0.25, 1.0),
                    sensor_rotation=(0.7, (1.0, 0.0, 0.0)),
                ),
                size=(1.0, 1.0),
                shape=(2, 2),
            )
        )
        cleanup.callback(scanner.close)

        expected_transform = agx.AffineMatrix4x4(
            agx.Quat(0.7, agx.Vec3(1.0, 0.0, 0.0)),
            agx.Vec3(0.5, -0.25, 1.0),
        )

        assert scanner.observer_frame.getRigidBody() == body
        assert agx.equivalent(scanner.observer_frame.getLocalTransform(), expected_transform)
        assert scanner.observer_frame in simulation.getObserverFrames()


def test_height_scanner_preserves_agx_observer_transform_order(simulation):
    _add_height_field(simulation, "observer_height_field")

    body = agx.RigidBody("body")
    simulation.add(body)
    body_to_origin = agx.AffineMatrix4x4(
        agx.Quat(0.4, agx.Vec3(0.0, 0.0, 1.0)),
        agx.Vec3(1.0, 2.0, 3.0),
    )
    source_observer = agx.ObserverFrame("source_observer", body, body_to_origin)
    simulation.add(source_observer)

    with CleanupStack() as cleanup:
        scanner = HeightScanner(
            HeightScannerCfg(
                height_field_geometry_name="observer_height_field",
                anchor=SensorAnchorCfg(
                    source_type="observer",
                    source_name="source_observer",
                    sensor_offset=(0.5, -0.25, 1.0),
                    sensor_rotation=(0.7, (1.0, 0.0, 0.0)),
                ),
                size=(1.0, 1.0),
                shape=(2, 2),
            )
        )
        cleanup.callback(scanner.close)

        origin_to_scanner = agx.AffineMatrix4x4(
            agx.Quat(0.7, agx.Vec3(1.0, 0.0, 0.0)),
            agx.Vec3(0.5, -0.25, 1.0),
        )
        expected = origin_to_scanner * body_to_origin

        assert agx.equivalent(scanner.observer_frame.getLocalTransform(), origin_to_scanner)
        assert agx.equivalent(scanner.observer_frame.getTransform(), expected)


def test_terrain_set_heights_uses_fortran_order():
    height_field = agxCollide.HeightField(3, 2, 2.0, 1.0)
    input_heights = np.array(
        [
            [0.0, 1.0],
            [2.0, 3.0],
            [4.0, 5.0],
        ]
    )

    set_heightfield_heights(height_field, input_heights)

    stored_heights = np.array([[height_field.getHeight(x, y) for y in range(2)] for x in range(3)])
    np.testing.assert_array_equal(stored_heights, input_heights)

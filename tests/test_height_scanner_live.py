"""Native live-view queries retain interpolation without copying the full grid."""

import agx
import agxCollide
import numpy as np
import pytest

from agxcave.agxenvs.sensors import HeightScanner, HeightScannerCfg, SensorAnchorCfg
from agxcave.agxenvs.terrains.terrain_model import set_heightfield_heights
from agxcave.agxenvs.utils.cleanup import CleanupStack


def _field(simulation):
    field = agxCollide.HeightField(5, 3, 4.0, 2.0)
    set_heightfield_heights(field, np.arange(15, dtype=float).reshape(5, 3) / 10.0)
    geometry = agxCollide.Geometry(field)
    geometry.setName("live_field")
    geometry.setPosition(agx.Vec3(10.0, -4.0, 0.0))
    simulation.add(geometry)
    return field


def _cfg() -> HeightScannerCfg:
    return HeightScannerCfg(
        height_field_geometry_name="live_field",
        anchor=SensorAnchorCfg(sensor_offset=(10.0, -4.0, 0.0)),
        size=(2.0, 1.0),
        shape=(2, 2),
        height_read_mode="live",
        bounds_error=False,
    )


@pytest.mark.parametrize("fill", [float("nan"), -9.0, None])
def test_live_queries_match_snapshot_interpolation_bounds_and_deformation(simulation, fill):
    field = _field(simulation)
    cfg = _cfg()
    cfg.fill_value = fill
    old_cfg = cfg.copy()
    old_cfg.height_read_mode = "snapshot"
    with CleanupStack() as cleanup:
        live = HeightScanner(cfg)
        cleanup.callback(live.close)
        snapshot = HeightScanner(old_cfg)
        cleanup.callback(snapshot.close)
        points = [
            np.array(p) for p in [(8.0, -5.0), (12.0, -3.0), (10.17, -4.13), (9.0, -4.7), (13.0, -4.0), (10.0, -6.0)]
        ]
        for iteration in range(3):
            for point in points:
                a, b = live.get_height_from_point(point), snapshot.get_height_from_point(point)
                assert a == b or (np.isnan(a) and np.isnan(b))
            np.testing.assert_array_equal(live.data, snapshot.data)
            set_heightfield_heights(field, np.arange(15, dtype=float).reshape(5, 3) / 7.0 + iteration)
            live.reset()
            snapshot.reset()


def test_live_mode_never_calls_full_copy_and_keeps_data_buffering(simulation, monkeypatch):
    field = _field(simulation)
    snapshot_cfg = _cfg()
    snapshot_cfg.height_read_mode = "snapshot"
    with CleanupStack() as cleanup:
        snapshot = HeightScanner(snapshot_cfg)
        cleanup.callback(snapshot.close)
        snapshot_initial = snapshot.data.copy()

        def unexpected_copy(_field):
            raise AssertionError("Live queries must not copy the complete heightfield")

        monkeypatch.setattr(HeightScanner, "_height_field_heights", staticmethod(unexpected_copy))
        live_cfg = _cfg()
        live_cfg.bounds_error = True
        scanner = HeightScanner(live_cfg)
        cleanup.callback(scanner.close)
        initial = scanner.data.copy()
        set_heightfield_heights(field, np.full((5, 3), 42.0))
        np.testing.assert_array_equal(scanner.data, initial)
        # Explicit live queries read current native heights, even within a tick;
        # the sampled data buffer still refreshes only when marked due.
        points = scanner.grid_points_world(0.0, scanner.observer_frame.getPosition())
        np.testing.assert_array_equal(scanner.scan_cached_heights(points), np.full((2, 2), 42.0))
        assert scanner.get_height_from_point(np.array([10.0, -4.0])) == 42.0
        np.testing.assert_array_equal(scanner.data, initial)
        # The default snapshot retains its sampled terrain until due, for both
        # point and grid queries, even when the underlying native grid changes.
        np.testing.assert_array_equal(snapshot.data, snapshot_initial)
        np.testing.assert_array_equal(snapshot.scan_cached_heights(points), snapshot_initial)
        assert snapshot.get_height_from_point(np.array([10.0, -4.0])) != 42.0
        simulation.stepForward()
        scanner.update(0.002)
        np.testing.assert_array_equal(scanner.data, np.full((2, 2), 42.0))
        set_heightfield_heights(field, np.full((5, 3), 43.0))
        scanner.reset()
        np.testing.assert_array_equal(scanner.data, np.full((2, 2), 43.0))
        set_heightfield_heights(field, np.full((5, 3), 44.0))
        # A failed query must not prevent the next fresh native read.
        with pytest.raises(ValueError, match="out of bounds"):
            scanner.get_height_from_point(np.array([100.0, 100.0]))
        assert scanner.get_height_from_point(np.array([10.0, -4.0])) == 44.0


def test_live_preserves_bounds_errors_and_relative_height_adjustment(simulation):
    _field(simulation)
    frame = agx.ObserverFrame()
    frame.setName("height_reference")
    frame.setPosition(agx.Vec3(0.0, 0.0, 1.25))
    simulation.add(frame)
    cfg = _cfg()
    cfg.bounds_error = True
    cfg.relative_heights_frame_name = "height_reference"
    cfg.heights_offset = 0.1
    old_cfg = cfg.copy()
    old_cfg.height_read_mode = "snapshot"
    with CleanupStack() as cleanup:
        live = HeightScanner(cfg)
        cleanup.callback(live.close)
        snapshot = HeightScanner(old_cfg)
        cleanup.callback(snapshot.close)
        np.testing.assert_array_equal(live.data, snapshot.data)
        for scanner in (live, snapshot):
            with pytest.raises(ValueError, match="out of bounds"):
                scanner.get_height_from_point(np.array([100.0, 100.0]))


@pytest.mark.parametrize("period, refresh", [(0.1, "step"), (0.0, "reset")])
def test_live_mode_rejects_snapshot_timing_contract_before_sensor_initialization(period, refresh):
    cfg = _cfg()
    cfg.update_period = period
    cfg.from_dict({"update_terrain_heights_every": refresh})
    with pytest.raises(ValueError, match="Live height queries"):
        HeightScanner(cfg)


def test_invalid_height_read_mode_is_rejected_before_sensor_initialization():
    cfg = _cfg()
    cfg.from_dict({"height_read_mode": "invalid"})
    with pytest.raises(ValueError, match="height_read_mode"):
        HeightScanner(cfg)

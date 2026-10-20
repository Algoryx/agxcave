"""Geometry and persistence contracts for segmented wood logs."""

import math
import random

import agx
import numpy as np
import pytest

from agxcave.agxenvs.assets.wood_logs import HexagonalLog, OctagonalLog
from agxcave.agxenvs.assets.wood_logs.log_pile import LogPile, SingleLogPile
from agxcave.agxenvs.assets.wood_logs.log_pile_cfg import LogPileCfg, WoodLogCfg
from agxcave.agxenvs.assets.wood_logs.wood_log import LOG_TYPES, LOG_TYPES_INV, LOGS


@pytest.fixture(params=[HexagonalLog, OctagonalLog], ids=["hexagonal", "octagonal"])
def log_type(request):
    return request.param


@pytest.fixture(autouse=True)
def preserve_random_state():
    numpy_state = np.random.get_state()
    python_state = random.getstate()
    try:
        yield
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)


def _xyz(vector):
    return (vector.x(), vector.y(), vector.z())


def _shapes(log):
    geometries = log.body.getGeometries()
    assert len(geometries) == 1
    return list(geometries[0].getShapes())


def _shapes_per_segment(log_type):
    return 3 if log_type is HexagonalLog else 4


def _half_extents(log_type, length, diameter):
    if log_type is HexagonalLog:
        return (length / 2, diameter / 4, diameter * math.sqrt(3) / 4)
    return (length / 2, diameter / (2 * (1 + math.sqrt(2))), diameter / 2)


def _geometry_snapshot(log):
    """Capture dimensions, positions and all orientation axes without quaternion sign ambiguity."""
    snapshot = []
    for shape in _shapes(log):
        transform = shape.getLocalTransform()
        rotation = transform.getRotate()
        snapshot.append(
            (
                *_xyz(shape.asBox().getHalfExtents()),
                *_xyz(transform.getTranslate()),
                *_xyz(rotation * agx.Vec3.X_AXIS()),
                *_xyz(rotation * agx.Vec3.Y_AXIS()),
                *_xyz(rotation * agx.Vec3.Z_AXIS()),
            )
        )
    return np.array(snapshot)


@pytest.mark.parametrize("num_segments", [1, 4, 8])
def test_straight_log_geometry(application, log_type, num_segments):
    cfg = WoodLogCfg(
        class_type=log_type,
        length=4.0,
        diameter=0.6,
        num_segments=num_segments,
        bend_angle_sigma=0.0,
        taper_ratio=1.0,
    )
    log = log_type(cfg)
    shapes = _shapes(log)
    count = _shapes_per_segment(log_type)
    assert len(shapes) == count * num_segments
    segment_length = cfg.length / num_segments
    for segment in range(num_segments):
        center_x = -cfg.length / 2 + (segment + 0.5) * segment_length
        for index, shape in enumerate(shapes[segment * count : (segment + 1) * count]):
            assert _xyz(shape.asBox().getHalfExtents()) == pytest.approx(
                _half_extents(log_type, segment_length, cfg.diameter)
            )
            transform = shape.getLocalTransform()
            assert _xyz(transform.getTranslate()) == pytest.approx((center_x, 0.0, 0.0))
            rotation = transform.getRotate()
            assert _xyz(rotation * agx.Vec3.X_AXIS()) == pytest.approx((1.0, 0.0, 0.0))
            angle = index * math.pi / count
            assert _xyz(rotation * agx.Vec3.Y_AXIS()) == pytest.approx((0.0, math.cos(angle), math.sin(angle)))
    start, end = log.get_endpoints()
    assert _xyz(start) == pytest.approx((-cfg.length / 2, 0.0, 0.0))
    assert _xyz(end) == pytest.approx((cfg.length / 2, 0.0, 0.0))


def test_bent_segments_follow_centerline(application, log_type, monkeypatch):
    # Two known Z bends allow expected centers and directions to be computed
    # independently with trigonometry, including every cross-section box.
    bends = iter([(0.0, math.pi / 6), (0.0, -math.pi / 12)])
    monkeypatch.setattr(np.random, "normal", lambda loc, scale, size: np.array(next(bends)))
    log = log_type(WoodLogCfg(class_type=log_type, length=4.0, num_segments=2, taper_ratio=1.0))
    count = _shapes_per_segment(log_type)
    shapes = _shapes(log)
    endpoint = np.array([-2.0, 0.0, 0.0])
    for segment, heading in enumerate([math.pi / 6, math.pi / 12]):
        direction = np.array([math.cos(heading), math.sin(heading), 0.0])
        center = endpoint + direction
        for shape in shapes[segment * count : (segment + 1) * count]:
            transform = shape.getLocalTransform()
            assert _xyz(transform.getTranslate()) == pytest.approx(center)
            axis = np.array(_xyz(transform.getRotate() * agx.Vec3.X_AXIS()))
            assert axis == pytest.approx(direction)
            assert center - axis == pytest.approx(endpoint)
            assert center + axis == pytest.approx(endpoint + 2 * direction)
        endpoint += 2 * direction
    start, end = log.get_endpoints()
    assert _xyz(start) == pytest.approx((-2.0, 0.0, 0.0))
    assert _xyz(end) == pytest.approx(endpoint)


@pytest.mark.parametrize("taper_ratio", [1.0, 0.8])
def test_segment_diameters_follow_taper(application, log_type, taper_ratio):
    cfg = WoodLogCfg(
        class_type=log_type,
        diameter=0.6,
        length=4.0,
        num_segments=4,
        bend_angle_sigma=0.0,
        taper_ratio=taper_ratio,
    )
    log = log_type(cfg)
    count = _shapes_per_segment(log_type)
    for segment in range(cfg.num_segments):
        # The configured diameter is at the center boundary; each box uses
        # the mean diameter of its segment's two boundaries.
        base = cfg.diameter * taper_ratio ** (segment - 2)
        top = base * taper_ratio
        expected = _half_extents(log_type, 1.0, (base + top) / 2)
        for shape in _shapes(log)[segment * count : (segment + 1) * count]:
            assert _xyz(shape.asBox().getHalfExtents()) == pytest.approx(expected)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="CompositeLog.get_endpoints uses matrix * point, which does not apply AGX world poses correctly.",
)
@pytest.mark.parametrize("bend_angle_sigma", [0.0, 0.1])
def test_endpoints_follow_body_pose(application, log_type, bend_angle_sigma):
    np.random.seed(42)
    log = log_type(WoodLogCfg(class_type=log_type, bend_angle_sigma=bend_angle_sigma))
    original = [_xyz(point) for point in log.get_endpoints()]
    # A 90 degree Z rotation followed by a translation has a simple independent oracle.
    log.body.setRotation(agx.Quat(math.pi / 2, agx.Vec3.Z_AXIS()))
    log.body.setPosition(agx.Vec3(1.0, 2.0, 3.0))
    for point, (x, y, z) in zip(log.get_endpoints(), original):
        assert _xyz(point) == pytest.approx((1.0 - y, 2.0 + x, 3.0 + z))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("num_segments", 0),
        ("num_segments", -1),
        ("bend_angle_sigma", -0.1),
        ("taper_ratio", 0.0),
        ("taper_ratio", -0.1),
        ("taper_ratio", 1.01),
    ],
)
def test_invalid_composite_log_configuration(log_type, field, value):
    cfg = WoodLogCfg(class_type=log_type, **{field: value})
    with pytest.raises(ValueError, match=field):
        log_type(cfg)


def test_log_geometry_is_reproducible_with_seed(application, log_type):
    cfg = WoodLogCfg(class_type=log_type, bend_angle_sigma=0.1)
    np.random.seed(17)
    first = log_type(cfg.copy())
    np.random.seed(17)
    second = log_type(cfg.copy())
    np.random.seed(18)
    different = log_type(cfg.copy())
    np.testing.assert_allclose(_geometry_snapshot(first), _geometry_snapshot(second))
    np.testing.assert_allclose([_xyz(p) for p in first.get_endpoints()], [_xyz(p) for p in second.get_endpoints()])
    assert not np.allclose(_geometry_snapshot(first), _geometry_snapshot(different))


def test_log_type_registration(log_type):
    name, type_id = ("hexagonal", 6) if log_type is HexagonalLog else ("octagonal", 7)
    assert LOGS[name] is log_type
    assert LOG_TYPES[log_type] == type_id
    assert LOG_TYPES_INV[type_id] is log_type
    assert len(set(LOG_TYPES.values())) == len(LOG_TYPES)


def test_log_pile_constructs_segmented_logs(application, log_type):
    pile = LogPile(
        LogPileCfg(
            num_logs=3,
            wood_log_cfg=WoodLogCfg(class_type=log_type, num_segments=2, bend_angle_sigma=0.0),
        )
    )
    assert len(pile.logs) == 3
    assert len(pile.assets) == len(pile.bodies) == 3
    for log in pile:
        assert type(log) is log_type
        assert len(_shapes(log)) == 2 * _shapes_per_segment(log_type)
        assert log.body.getGeometries()[0].getMaterial().getName() == "LogMaterial"


def test_save_load_preserves_log_type_dimensions_and_pose(application, log_type, tmp_path):
    pile = SingleLogPile(
        cfg=LogPileCfg(wood_log_cfg=WoodLogCfg(class_type=log_type, length=3.0, diameter=0.3), num_logs=1)
    )
    original = pile.logs[0]
    original.body.setPosition(agx.Vec3(1.0, 2.0, 3.0))
    original.body.setRotation(agx.Quat(0.7, agx.Vec3.Z_AXIS()))
    path = tmp_path / "logs.bin"
    pile.save(path)
    loaded = LogPile.from_file(path)
    assert len(loaded.logs) == 1
    restored = loaded.logs[0]
    assert type(restored) is log_type
    assert restored.length == pytest.approx(original.length)
    assert restored.diameter == pytest.approx(original.diameter)
    assert restored.cfg.color == pytest.approx(original.cfg.color)
    assert agx.equivalent(restored.body.getTransform(), original.body.getTransform(), 1e-6)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="The binary log format does not store num_segments, bend_angle_sigma or taper_ratio.",
)
def test_save_load_preserves_composite_configuration(application, log_type, tmp_path):
    cfg = WoodLogCfg(class_type=log_type, num_segments=3, bend_angle_sigma=0.1, taper_ratio=0.8)
    pile = SingleLogPile(cfg=LogPileCfg(wood_log_cfg=cfg, num_logs=1))
    path = tmp_path / "composite.bin"
    pile.save(path)
    restored = LogPile.from_file(path).logs[0]
    assert (restored.cfg.num_segments, restored.cfg.bend_angle_sigma, restored.cfg.taper_ratio) == (
        cfg.num_segments,
        cfg.bend_angle_sigma,
        cfg.taper_ratio,
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Loading resamples segment bends because sampled geometry is not serialized.",
)
def test_save_load_preserves_sampled_geometry(application, log_type, tmp_path):
    # Default configuration isolates lost random bends from lost configuration.
    np.random.seed(42)
    pile = SingleLogPile(cfg=LogPileCfg(wood_log_cfg=WoodLogCfg(class_type=log_type), num_logs=1))
    original = _geometry_snapshot(pile.logs[0])
    path = tmp_path / "bent.bin"
    pile.save(path)
    restored = LogPile.from_file(path).logs[0]
    np.testing.assert_allclose(_geometry_snapshot(restored), original, atol=1e-6)

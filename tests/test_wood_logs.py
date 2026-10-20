"""Geometry and persistence contracts for segmented wood logs."""

import math
import random
import struct
import copy
import json

import agx
import numpy as np
import pytest

from agxcave.agxenvs.assets.wood_logs import HexagonalLog, OctagonalLog
from agxcave.agxenvs.assets.wood_logs.log_pile import LogPile, SingleLogPile, load_pile_info
from agxcave.agxenvs.assets.wood_logs.log_pile_cfg import LogPileCfg, WoodLogCfg
from agxcave.agxenvs.assets.wood_logs.wood_log import (
    LOG_TYPES,
    LOG_TYPES_INV,
    LOGS,
    CylinderLog,
    Log,
    MeshLog,
    MultiSkewLog,
    MultiSquareLog,
    SquareLog,
    TestLog as RandomDiameterLog,
)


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
    np.testing.assert_allclose(_geometry_snapshot(restored), _geometry_snapshot(pile.logs[0]), atol=1e-12)


def test_save_load_preserves_sampled_geometry(application, log_type, tmp_path, monkeypatch):
    # Default configuration isolates lost random bends from lost configuration.
    np.random.seed(42)
    pile = SingleLogPile(cfg=LogPileCfg(wood_log_cfg=WoodLogCfg(class_type=log_type), num_logs=1))
    original = _geometry_snapshot(pile.logs[0])
    path = tmp_path / "bent.bin"
    pile.save(path)
    original_endpoints = [_xyz(p) for p in pile.logs[0].get_endpoints()]

    def reject_resampling(*args, **kwargs):
        pytest.fail("Loading saved bends must not sample new bends.")

    monkeypatch.setattr(np.random, "normal", reject_resampling)
    restored = LogPile.from_file(path).logs[0]
    np.testing.assert_allclose(_geometry_snapshot(restored), original, atol=1e-12)
    np.testing.assert_allclose([_xyz(p) for p in restored.get_endpoints()], original_endpoints, atol=1e-12)


@pytest.mark.parametrize("segment_bends", [(), ((0.0, 0.0),), ((0.0,), (0.0,)), ((0.0, 0.0), (float("nan"), 0.0))])
def test_invalid_saved_segment_bends(log_type, segment_bends):
    cfg = WoodLogCfg(class_type=log_type, num_segments=2, segment_bends=segment_bends)
    with pytest.raises(ValueError, match="segment_bends"):
        log_type(cfg)


def test_explicit_segment_bends_override_sampling(application, log_type, monkeypatch):
    def reject_resampling(*args, **kwargs):
        pytest.fail("Explicit segment bends must not sample random angles.")

    monkeypatch.setattr(np.random, "normal", reject_resampling)
    cfg = WoodLogCfg(
        class_type=log_type,
        length=2.0,
        num_segments=1,
        segment_bends=((0.0, math.pi / 2),),
    )
    log = log_type(cfg)
    start, end = log.get_endpoints()
    assert _xyz(start) == pytest.approx((-1.0, 0.0, 0.0))
    assert _xyz(end) == pytest.approx((-1.0, 2.0, 0.0))
    assert log.get_properties()["segment_bends"] == cfg.segment_bends


def test_save_load_preserves_mixed_pile_after_shuffle(application, tmp_path, monkeypatch):
    # Force a nonidentity shuffle so positional zips cannot silently pass.
    monkeypatch.setattr(random, "shuffle", lambda logs: logs.reverse())
    hex_cfg = WoodLogCfg(class_type=HexagonalLog, length=2.0, num_segments=2, taper_ratio=0.9)
    oct_cfg = WoodLogCfg(class_type=OctagonalLog, length=3.0, num_segments=3, taper_ratio=0.8)
    pile = LogPile(LogPileCfg(wood_log_cfg=hex_cfg, num_logs=2, rigid_bodies={"hex": hex_cfg, "oct": oct_cfg}))
    for index, log in enumerate(pile):
        log.body.setPosition(agx.Vec3(index + 1.0, 2.0, 3.0))
        log.body.setRotation(agx.Quat(index + 0.3, agx.Vec3.Z_AXIS()))
    path = tmp_path / "mixed.bin"
    pile.save(path, {"grip_position": (1.0, 2.0, 3.0), "grip_direction": (0.0, 1.0, 0.0)})
    header, _ = load_pile_info(path)
    assert header["pile_type"] is LogPile
    assert header["grip_position"] == pytest.approx((1.0, 2.0, 3.0))
    assert header["grip_direction"] == pytest.approx((0.0, 1.0, 0.0))
    restored = LogPile.from_file(path)
    copied = LogPile.from_list(pile.logs)
    for result in (restored, copied):
        assert len(result) == 2
        for original, loaded in zip(
            sorted(pile, key=lambda log: log.length), sorted(result, key=lambda log: log.length)
        ):
            assert type(loaded) is type(original)
            assert agx.equivalent(loaded.body.getTransform(), original.body.getTransform(), 1e-12)
            np.testing.assert_allclose(_geometry_snapshot(loaded), _geometry_snapshot(original), atol=1e-12)
            np.testing.assert_allclose(
                [_xyz(p) for p in loaded.get_endpoints()], [_xyz(p) for p in original.get_endpoints()], atol=1e-12
            )


@pytest.mark.parametrize("legacy_log_type", [SquareLog, HexagonalLog, OctagonalLog])
def test_load_legacy_fixed_record_file(application, tmp_path, legacy_log_type):
    # Freeze the original on-disk layout independently of production dtypes.
    transform = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 2, 3, 1]
    header = struct.pack("<QQQ6f", 0, 0, 1, 1, 2, 3, 0, 1, 0)
    record = struct.pack("<Qff16f3dQ", LOG_TYPES[legacy_log_type], 0.25, 2.0, *transform, 0.4, 0.2, 0.2, 0)
    path = tmp_path / "legacy.bin"
    path.write_bytes(header + record)
    info, records = load_pile_info(path)
    assert info["pile_type"] is SingleLogPile
    assert info["grip_position"] == pytest.approx((1.0, 2.0, 3.0))
    assert len(records) == 1
    loaded = LogPile.from_file(path).logs[0]
    assert type(loaded) is legacy_log_type
    assert loaded.length == 2.0
    assert loaded.diameter == 0.25
    assert _xyz(loaded.body.getPosition()) == pytest.approx((1.0, 2.0, 3.0))
    if legacy_log_type is not SquareLog:
        defaults = WoodLogCfg()
        assert loaded.cfg.num_segments == defaults.num_segments
        assert loaded.cfg.bend_angle_sigma == defaults.bend_angle_sigma
        assert loaded.cfg.taper_ratio == defaults.taper_ratio
    # Legacy input can be migrated simply by saving the loaded pile.
    migrated = tmp_path / "migrated.bin"
    LogPile.from_list([loaded]).save(migrated)
    assert migrated.read_bytes().startswith(b"AGXCPILE")
    assert type(LogPile.from_file(migrated).logs[0]) is legacy_log_type


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        (b"AGXCPILE" + struct.pack("<I", 99), "Unsupported log pile file version"),
        (b"AGXCPILE\x01", "Truncated log pile file version"),
        (b"", "Truncated legacy log pile header"),
        (struct.pack("<QQQ6f", 0, 0, 1, 0, 0, 0, 0, 0, 0), "Truncated legacy log pile records"),
        (b'AGXCPILE\x01\x00\x00\x00{"header":{"num_logs":1},"logs":[]}', "header count"),
    ],
)
def test_rejects_unsupported_or_truncated_pile_file(tmp_path, contents, message):
    path = tmp_path / "invalid.bin"
    path.write_bytes(contents)
    with pytest.raises(ValueError, match=message):
        load_pile_info(path)


def test_from_properties_restores_segmented_log(application, log_type, monkeypatch):
    original = log_type(
        WoodLogCfg(
            class_type=log_type, length=3.1, diameter=0.7, num_segments=3, taper_ratio=0.8, color=(0.1, 0.3, 0.6)
        )
    )
    original.set_pose(agx.AffineMatrix4x4(agx.Quat(0.7, agx.Vec3.Y_AXIS()), agx.Vec3(1, 2, 3)))
    # Exercise dictionaries decoded from JSON as well as preserving caller-owned data.
    properties = json.loads(json.dumps(original.get_properties()))
    before = copy.deepcopy(properties)

    def reject_resampling(*args, **kwargs):
        pytest.fail("from_properties must restore recorded geometry without resampling bends.")

    monkeypatch.setattr(np.random, "normal", reject_resampling)
    for factory in (Log, log_type):
        restored = factory.from_properties(properties)
        assert type(restored) is log_type
        assert restored.body is not original.body
        assert json.loads(json.dumps(restored.get_properties())) == before
        np.testing.assert_allclose(_geometry_snapshot(restored), _geometry_snapshot(original), atol=1e-12)
        np.testing.assert_allclose(
            [_xyz(p) for p in restored.get_endpoints()], [_xyz(p) for p in original.get_endpoints()], atol=1e-12
        )
    assert properties == before
    properties["color"][0] = 0.9
    assert restored.cfg.color == pytest.approx((0.1, 0.3, 0.6))


def test_from_properties_rejects_mismatched_subclass(application):
    properties = HexagonalLog(WoodLogCfg(class_type=HexagonalLog)).get_properties()
    with pytest.raises(ValueError, match="HexagonalLog.*OctagonalLog"):
        OctagonalLog.from_properties(properties)


@pytest.mark.parametrize("simple_log_type", [CylinderLog, SquareLog, MultiSquareLog, MultiSkewLog, RandomDiameterLog])
def test_from_properties_restores_other_log_types(application, simple_log_type, tmp_path):
    cfg = WoodLogCfg(class_type=simple_log_type, diameter=0.7, length=2.3, color=(0.6, 0.2, 0.1), skew=1.3)
    if simple_log_type is MultiSquareLog:
        cfg.num_boxes = 5
    original = simple_log_type(cfg)
    original.set_pose(agx.AffineMatrix4x4(agx.Quat(0.4, agx.Vec3.Z_AXIS()), agx.Vec3(1, 2, 3)))
    properties = original.get_properties()
    restored = Log.from_properties(properties)
    assert type(restored) is simple_log_type
    assert restored.get_properties() == properties
    if simple_log_type is CylinderLog:
        first, second = _shapes(original)[0].asCylinder(), _shapes(restored)[0].asCylinder()
        assert first.getRadius() == second.getRadius()
        assert first.getHeight() == second.getHeight()
    else:
        np.testing.assert_allclose(_geometry_snapshot(restored), _geometry_snapshot(original), atol=1e-12)
    # Pile copying and file loading share the factory's configuration decoder.
    copied = LogPile.from_list([original])
    path = tmp_path / "other_log.bin"
    copied.save(path)
    assert copied.logs[0].get_properties() == properties
    assert LogPile.from_file(path).logs[0].get_properties() == properties


def test_from_properties_restores_mesh_source_and_geometry(application, tmp_path):
    mesh_file = tmp_path / "tetrahedron.obj"
    mesh_file.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n")
    original = MeshLog(WoodLogCfg(class_type=MeshLog, mesh_file=str(mesh_file), diameter=0.4, length=2.0))
    properties = original.get_properties()
    restored = Log.from_properties(properties)
    assert type(restored) is MeshLog
    assert restored.get_properties() == properties
    original_mesh = _shapes(original)[0].asTrimesh()
    restored_mesh = _shapes(restored)[0].asTrimesh()
    assert restored_mesh.getNumVertices() == original_mesh.getNumVertices()
    np.testing.assert_allclose(
        [_xyz(restored_mesh.getVertex(index)) for index in range(restored_mesh.getNumVertices())],
        [_xyz(original_mesh.getVertex(index)) for index in range(original_mesh.getNumVertices())],
    )


def test_set_pose_updates_world_pose_and_preserves_geometry(application, log_type):
    log = log_type(WoodLogCfg(class_type=log_type))
    geometry = _geometry_snapshot(log)
    properties = log.get_properties()
    endpoints = [_xyz(p) for p in log.get_endpoints()]
    log.body.setVelocity(agx.Vec3(0.1, 0.2, 0.3))
    pose = agx.AffineMatrix4x4(agx.Quat(math.pi / 2, agx.Vec3.Z_AXIS()), agx.Vec3(1, 2, 3))

    log.set_pose(pose)

    assert agx.equivalent(log.body.getTransform(), pose, 1e-12)
    np.testing.assert_allclose(_geometry_snapshot(log), geometry, atol=1e-12)
    assert _xyz(log.body.getVelocity()) == pytest.approx((0.1, 0.2, 0.3))
    assert {key: value for key, value in log.get_properties().items() if key != "transform"} == {
        key: value for key, value in properties.items() if key != "transform"
    }
    for point, (x, y, z) in zip(log.get_endpoints(), endpoints):
        assert _xyz(point) == pytest.approx((1 - y, 2 + x, 3 + z))

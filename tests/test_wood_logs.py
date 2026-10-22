"""Geometry and persistence contracts for segmented wood logs."""

import copy
import json
import math
import random
import struct
from dataclasses import fields
from typing import cast

import agx
import numpy as np
import pytest
import yaml
from omegaconf import OmegaConf

from agxcave.agxenvs.assets import RigidBody, RigidBodyCfg
from agxcave.agxenvs.assets.wood_logs import HexagonalLog, OctagonalLog
from agxcave.agxenvs.assets.wood_logs.log_pile import LogPile, SingleLogPile, load_pile_info
from agxcave.agxenvs.assets.wood_logs.log_pile_cfg import LogPileCfg
from agxcave.agxenvs.assets.wood_logs.wood_log_cfg import (
    LOG_CFG_TYPES,
    CompositeGeometryCfg,
    CylinderLogCfg,
    HexagonalLogCfg,
    MeshLogCfg,
    MultiSkewLogCfg,
    MultiSquareLogCfg,
    OctagonalLogCfg,
    SquareLogCfg,
    TestLogCfg as RandomDiameterLogCfg,
    WoodLogCfg,
)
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
)
from agxcave.agxenvs.assets.wood_logs.wood_log import (
    TestLog as RandomDiameterLog,
)
from agxcave.agxenvs.utils.configclass import ConfigBase, configclass


@configclass
class CompositeOverrideSceneCfg(ConfigBase):
    log_pile: LogPileCfg = LogPileCfg(wood_log_cfg=CylinderLogCfg(), num_logs=1)


@configclass
class CompositeOverrideEnvCfg(ConfigBase):
    scene: CompositeOverrideSceneCfg = CompositeOverrideSceneCfg()


@pytest.fixture(params=[HexagonalLog, OctagonalLog], ids=["hexagonal", "octagonal"])
def log_type(request):
    return request.param


def _composite_cfg_type(log_class) -> type[WoodLogCfg]:
    return HexagonalLogCfg if log_class is HexagonalLog else OctagonalLogCfg


def _composite_geometry(cfg: WoodLogCfg) -> CompositeGeometryCfg:
    assert cfg.composite.num_segments > 1
    return cfg.composite


@pytest.fixture(autouse=True)
def preserve_random_state():
    numpy_state = np.random.get_state()
    python_state = random.getstate()
    try:
        yield
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)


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
        if isinstance(log, CylinderLog):
            cylinder = shape.asCylinder()
            dimensions = (cylinder.getRadius(), cylinder.getHeight(), 0.0)
        else:
            dimensions = tuple(shape.asBox().getHalfExtents())
        snapshot.append(
            (
                *dimensions,
                *tuple(transform.getTranslate()),
                *tuple(rotation * agx.Vec3.X_AXIS()),
                *tuple(rotation * agx.Vec3.Y_AXIS()),
                *tuple(rotation * agx.Vec3.Z_AXIS()),
            )
        )
    return np.array(snapshot)


@pytest.mark.parametrize("num_segments", [1, 4, 8])
def test_straight_log_geometry(application, log_type, num_segments):
    cfg = _composite_cfg_type(log_type)(
        length=4.0,
        diameter=0.6,
        composite=CompositeGeometryCfg(num_segments=num_segments, bend_angle_sigma=0.0, taper_ratio=1.0),
    )
    log = log_type(cfg)
    shapes = _shapes(log)
    count = _shapes_per_segment(log_type)
    assert len(shapes) == count * num_segments
    segment_length = cfg.length / num_segments
    for segment in range(num_segments):
        center_x = -cfg.length / 2 + (segment + 0.5) * segment_length
        for index, shape in enumerate(shapes[segment * count : (segment + 1) * count]):
            assert tuple(shape.asBox().getHalfExtents()) == pytest.approx(
                _half_extents(log_type, segment_length, cfg.diameter)
            )
            transform = shape.getLocalTransform()
            assert tuple(transform.getTranslate()) == pytest.approx((center_x, 0.0, 0.0))
            rotation = transform.getRotate()
            assert tuple(rotation * agx.Vec3.X_AXIS()) == pytest.approx((1.0, 0.0, 0.0))
            angle = index * math.pi / count
            assert tuple(rotation * agx.Vec3.Y_AXIS()) == pytest.approx((0.0, math.cos(angle), math.sin(angle)))
    start, end = log.get_endpoints()
    assert tuple(start) == pytest.approx((-cfg.length / 2, 0.0, 0.0))
    assert tuple(end) == pytest.approx((cfg.length / 2, 0.0, 0.0))


def test_bent_segments_follow_centerline(application, log_type, monkeypatch):
    # Two known Z bends allow expected centers and directions to be computed
    # independently with trigonometry, including every cross-section box.
    bends = iter([(0.0, math.pi / 6), (0.0, -math.pi / 12)])
    monkeypatch.setattr(np.random, "normal", lambda loc, scale, size: np.array(next(bends)))
    log = log_type(
        _composite_cfg_type(log_type)(length=4.0, composite=CompositeGeometryCfg(num_segments=2, taper_ratio=1.0))
    )
    count = _shapes_per_segment(log_type)
    shapes = _shapes(log)
    endpoint = np.array([-2.0, 0.0, 0.0])
    for segment, heading in enumerate([math.pi / 6, math.pi / 12]):
        direction = np.array([math.cos(heading), math.sin(heading), 0.0])
        center = endpoint + direction
        for shape in shapes[segment * count : (segment + 1) * count]:
            transform = shape.getLocalTransform()
            assert tuple(transform.getTranslate()) == pytest.approx(center)
            axis = np.array(tuple(transform.getRotate() * agx.Vec3.X_AXIS()))
            assert axis == pytest.approx(direction)
            assert center - axis == pytest.approx(endpoint)
            assert center + axis == pytest.approx(endpoint + 2 * direction)
        endpoint += 2 * direction
    start, end = log.get_endpoints()
    assert tuple(start) == pytest.approx((-2.0, 0.0, 0.0))
    assert tuple(end) == pytest.approx(endpoint)


@pytest.mark.parametrize("taper_ratio", [1.0, 0.8])
def test_segment_diameters_follow_taper(application, log_type, taper_ratio):
    cfg = _composite_cfg_type(log_type)(
        diameter=0.6,
        length=4.0,
        composite=CompositeGeometryCfg(num_segments=4, bend_angle_sigma=0.0, taper_ratio=taper_ratio),
    )
    log = log_type(cfg)
    count = _shapes_per_segment(log_type)
    for segment in range(_composite_geometry(cfg).num_segments):
        # The configured diameter is at the center boundary; each box uses
        # the mean diameter of its segment's two boundaries.
        base = cfg.diameter * taper_ratio ** (segment - 2)
        top = base * taper_ratio
        expected = _half_extents(log_type, 1.0, (base + top) / 2)
        for shape in _shapes(log)[segment * count : (segment + 1) * count]:
            assert tuple(shape.asBox().getHalfExtents()) == pytest.approx(expected)


@pytest.mark.parametrize("bend_angle_sigma", [0.0, 0.1])
def test_endpoints_follow_body_pose(application, log_type, bend_angle_sigma):
    np.random.seed(42)
    log = log_type(
        _composite_cfg_type(log_type)(composite=CompositeGeometryCfg(num_segments=8, bend_angle_sigma=bend_angle_sigma))
    )
    original = [tuple(point) for point in log.get_endpoints()]
    # A 90 degree Z rotation followed by a translation has a simple independent oracle.
    log.body.setRotation(agx.Quat(math.pi / 2, agx.Vec3.Z_AXIS()))
    log.body.setPosition(agx.Vec3(1.0, 2.0, 3.0))
    for point, (x, y, z) in zip(log.get_endpoints(), original):
        assert tuple(point) == pytest.approx((1.0 - y, 2.0 + x, 3.0 + z))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("num_segments", 0),
        ("num_segments", -1),
        ("num_segments", 1.5),
        ("num_segments", None),
        ("bend_angle_sigma", -0.1),
        ("bend_angle_sigma", float("nan")),
        ("bend_angle_sigma", float("inf")),
        ("taper_ratio", 0.0),
        ("taper_ratio", -0.1),
        ("taper_ratio", 1.01),
    ],
)
def test_invalid_composite_log_configuration(log_type, field, value):
    cfg = _composite_cfg_type(log_type)(composite=CompositeGeometryCfg(**{"num_segments": 8, field: value}))
    with pytest.raises(ValueError, match=field):
        log_type(cfg)


def test_log_geometry_is_reproducible_with_seed(application, log_type):
    cfg = _composite_cfg_type(log_type)(composite=CompositeGeometryCfg(num_segments=8, bend_angle_sigma=0.1))
    np.random.seed(17)
    first = log_type(cfg.copy())
    np.random.seed(17)
    second = log_type(cfg.copy())
    np.random.seed(18)
    different = log_type(cfg.copy())
    np.testing.assert_allclose(_geometry_snapshot(first), _geometry_snapshot(second))
    np.testing.assert_allclose([tuple(p) for p in first.get_endpoints()], [tuple(p) for p in second.get_endpoints()])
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
            wood_log_cfg=_composite_cfg_type(log_type)(
                composite=CompositeGeometryCfg(num_segments=2, bend_angle_sigma=0.0)
            ),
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
        cfg=LogPileCfg(
            wood_log_cfg=_composite_cfg_type(log_type)(
                length=3.0, diameter=0.3, composite=CompositeGeometryCfg(num_segments=8)
            ),
            num_logs=1,
        )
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
    cfg = _composite_cfg_type(log_type)(
        composite=CompositeGeometryCfg(num_segments=3, bend_angle_sigma=0.1, taper_ratio=0.8)
    )
    pile = SingleLogPile(cfg=LogPileCfg(wood_log_cfg=cfg, num_logs=1))
    path = tmp_path / "composite.bin"
    pile.save(path)
    restored = LogPile.from_file(path).logs[0]
    assert isinstance(restored.cfg, WoodLogCfg)
    assert (
        _composite_geometry(restored.cfg).num_segments,
        _composite_geometry(restored.cfg).bend_angle_sigma,
        _composite_geometry(restored.cfg).taper_ratio,
    ) == (
        _composite_geometry(cfg).num_segments,
        _composite_geometry(cfg).bend_angle_sigma,
        _composite_geometry(cfg).taper_ratio,
    )
    np.testing.assert_allclose(_geometry_snapshot(restored), _geometry_snapshot(pile.logs[0]), atol=1e-12)


def test_save_load_preserves_sampled_geometry(application, log_type, tmp_path, monkeypatch):
    # Default configuration isolates lost random bends from lost configuration.
    np.random.seed(42)
    pile = SingleLogPile(
        cfg=LogPileCfg(
            wood_log_cfg=_composite_cfg_type(log_type)(composite=CompositeGeometryCfg(num_segments=8)), num_logs=1
        )
    )
    original = _geometry_snapshot(pile.logs[0])
    path = tmp_path / "bent.bin"
    pile.save(path)
    original_endpoints = [tuple(p) for p in pile.logs[0].get_endpoints()]

    def reject_resampling(*args, **kwargs):
        pytest.fail("Loading saved bends must not sample new bends.")

    monkeypatch.setattr(np.random, "normal", reject_resampling)
    restored = LogPile.from_file(path).logs[0]
    np.testing.assert_allclose(_geometry_snapshot(restored), original, atol=1e-12)
    np.testing.assert_allclose([tuple(p) for p in restored.get_endpoints()], original_endpoints, atol=1e-12)


@pytest.mark.parametrize("segment_bends", [(), ((0.0, 0.0),), ((0.0,), (0.0,)), ((0.0, 0.0), (float("nan"), 0.0))])
def test_invalid_saved_segment_bends(log_type, segment_bends):
    cfg = _composite_cfg_type(log_type)(composite=CompositeGeometryCfg(num_segments=2, segment_bends=segment_bends))
    with pytest.raises(ValueError, match="segment_bends"):
        log_type(cfg)


def test_explicit_segment_bends_override_sampling(application, log_type, monkeypatch):
    def reject_resampling(*args, **kwargs):
        pytest.fail("Explicit segment bends must not sample random angles.")

    monkeypatch.setattr(np.random, "normal", reject_resampling)
    cfg = _composite_cfg_type(log_type)(
        length=2.0,
        composite=CompositeGeometryCfg(num_segments=2, segment_bends=((0.0, math.pi / 2), (0.0, 0.0))),
    )
    log = log_type(cfg)
    start, end = log.get_endpoints()
    assert tuple(start) == pytest.approx((-1.0, 0.0, 0.0))
    assert tuple(end) == pytest.approx((-1.0, 2.0, 0.0))
    assert log.get_properties()["composite"]["segment_bends"] == _composite_geometry(cfg).segment_bends


def test_save_load_preserves_mixed_pile_after_shuffle(application, tmp_path, monkeypatch):
    # Force a nonidentity shuffle so positional zips cannot silently pass.
    monkeypatch.setattr(random, "shuffle", lambda logs: logs.reverse())
    hex_cfg = HexagonalLogCfg(length=2.0, composite=CompositeGeometryCfg(num_segments=2, taper_ratio=0.9))
    oct_cfg = OctagonalLogCfg(length=3.0, composite=CompositeGeometryCfg(num_segments=3, taper_ratio=0.8))
    pile = LogPile(LogPileCfg(rigid_bodies={"hex": hex_cfg, "oct": oct_cfg}))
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
                [tuple(p) for p in loaded.get_endpoints()], [tuple(p) for p in original.get_endpoints()], atol=1e-12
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
    assert tuple(loaded.body.getPosition()) == pytest.approx((1.0, 2.0, 3.0))
    assert loaded.cfg.composite.num_segments == 1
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
        _composite_cfg_type(log_type)(
            length=3.1,
            diameter=0.7,
            color=(0.1, 0.3, 0.6),
            composite=CompositeGeometryCfg(num_segments=3, taper_ratio=0.8),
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
        assert type(restored.cfg) is _composite_cfg_type(log_type)
        assert restored.body is not original.body
        assert json.loads(json.dumps(restored.get_properties())) == before
        np.testing.assert_allclose(_geometry_snapshot(restored), _geometry_snapshot(original), atol=1e-12)
        np.testing.assert_allclose(
            [tuple(p) for p in restored.get_endpoints()], [tuple(p) for p in original.get_endpoints()], atol=1e-12
        )
    assert properties == before
    properties["color"][0] = 0.9
    assert restored.cfg.color == pytest.approx((0.1, 0.3, 0.6))


def test_from_properties_rejects_mismatched_subclass(application):
    properties = HexagonalLog(HexagonalLogCfg(composite=CompositeGeometryCfg(num_segments=8))).get_properties()
    with pytest.raises(ValueError, match="HexagonalLog.*OctagonalLog"):
        OctagonalLog.from_properties(properties)


@pytest.mark.parametrize("simple_log_type", [CylinderLog, SquareLog, MultiSquareLog, MultiSkewLog, RandomDiameterLog])
def test_from_properties_restores_other_log_types(application, simple_log_type, tmp_path):
    cfg = LOG_CFG_TYPES[simple_log_type](diameter=0.7, length=2.3, color=(0.6, 0.2, 0.1))
    if isinstance(cfg, MultiSquareLogCfg):
        cfg.num_boxes = 5
    if isinstance(cfg, MultiSkewLogCfg):
        cfg.skew = 1.3
    original = simple_log_type(cfg)
    original.set_pose(agx.AffineMatrix4x4(agx.Quat(0.4, agx.Vec3.Z_AXIS()), agx.Vec3(1, 2, 3)))
    properties = original.get_properties()
    restored = Log.from_properties(properties)
    assert type(restored) is simple_log_type
    assert type(restored.cfg) is LOG_CFG_TYPES[simple_log_type]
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
    original = MeshLog(MeshLogCfg(mesh_file=str(mesh_file), diameter=0.4, length=2.0))
    properties = original.get_properties()
    restored = Log.from_properties(properties)
    assert type(restored) is MeshLog
    assert type(restored.cfg) is MeshLogCfg
    assert restored.get_properties() == properties
    original_mesh = _shapes(original)[0].asTrimesh()
    restored_mesh = _shapes(restored)[0].asTrimesh()
    assert restored_mesh.getNumVertices() == original_mesh.getNumVertices()
    np.testing.assert_allclose(
        [tuple(restored_mesh.getVertex(index)) for index in range(restored_mesh.getNumVertices())],
        [tuple(original_mesh.getVertex(index)) for index in range(original_mesh.getNumVertices())],
    )


def test_set_pose_updates_world_pose_and_preserves_geometry(application, log_type):
    log = log_type(_composite_cfg_type(log_type)(composite=CompositeGeometryCfg(num_segments=8)))
    geometry = _geometry_snapshot(log)
    properties = log.get_properties()
    endpoints = [tuple(p) for p in log.get_endpoints()]
    log.body.setVelocity(agx.Vec3(0.1, 0.2, 0.3))
    pose = agx.AffineMatrix4x4(agx.Quat(math.pi / 2, agx.Vec3.Z_AXIS()), agx.Vec3(1, 2, 3))

    log.set_pose(pose)

    assert agx.equivalent(log.body.getTransform(), pose, 1e-12)
    np.testing.assert_allclose(_geometry_snapshot(log), geometry, atol=1e-12)
    assert tuple(log.body.getVelocity()) == pytest.approx((0.1, 0.2, 0.3))
    assert {key: value for key, value in log.get_properties().items() if key != "transform"} == {
        key: value for key, value in properties.items() if key != "transform"
    }
    for point, (x, y, z) in zip(log.get_endpoints(), endpoints):
        assert tuple(point) == pytest.approx((1 - y, 2 + x, 3 + z))


def test_explicit_log_configs_preserve_types_names_and_order(application, monkeypatch):
    monkeypatch.setattr(random, "shuffle", lambda logs: logs.reverse())
    configs = [
        HexagonalLogCfg(name="hex", length=2.0, composite=CompositeGeometryCfg(num_segments=2)),
        OctagonalLogCfg(length=3.0, composite=CompositeGeometryCfg(num_segments=3)),
    ]
    pile = LogPile(LogPileCfg(rigid_bodies={f"Log_{index:05}": config for index, config in enumerate(configs)}))
    assert len(pile) == 2
    assert [type(log) for log in pile] == [HexagonalLog, OctagonalLog]
    assert [log.body.getName() for log in pile] == ["hex", "Log_00001"]
    assert [len(_shapes(log)) for log in pile] == [6, 12]
    assert [log.length for log in pile] == [2.0, 3.0]
    assert all(_composite_geometry(cfg).segment_bends is None for cfg in configs)
    assert configs[1].name is None
    pile.reset()
    assert [log.body.getName() for log in pile] == ["hex", "Log_00001"]


@pytest.mark.parametrize("body_name", [None, "shared"])
def test_explicit_mapping_keys_identify_assets_independently_of_body_names(application, body_name):
    cfg = LogPileCfg(
        rigid_bodies={
            "z_first": CylinderLogCfg(name=body_name, length=2.0),
            "a_second": SquareLogCfg(name=body_name, length=3.0),
        }
    )
    pile = LogPile(cfg)
    assert list(pile.assets) == ["z_first", "a_second"]
    assert list(pile.bodies) == ["z_first", "a_second"]
    assert pile.logs == list(pile.assets.values())
    expected_names = ["z_first", "a_second"] if body_name is None else [body_name, body_name]
    assert [log.body.getName() for log in pile] == expected_names
    for key, asset in pile.assets.items():
        assert pile.bodies[key] is asset.body
        assert asset.cfg is not cfg.rigid_bodies[key]
    pile.reset()
    assert [log.body.getName() for log in pile] == expected_names


def test_explicit_pile_construction_preserves_caller_config_for_reuse(application):
    cfg = LogPileCfg(
        rigid_bodies={
            "named": HexagonalLogCfg(length=2.0, composite=CompositeGeometryCfg(num_segments=8)),
        }
    )
    original = cfg.to_dict()
    first = LogPile(cfg)
    cfg.validate()
    assert cfg.to_dict() == original
    assert first.cfg is not cfg
    assert cfg.rigid_bodies["named"].name is None
    assert cast(WoodLogCfg, cfg.rigid_bodies["named"]).composite.segment_bends is None
    assert cast(Log, first.assets["named"]).cfg.composite.segment_bends is not None

    second_cfg = cfg.copy()
    cast(WoodLogCfg, second_cfg.rigid_bodies["named"]).length = 4.0
    second = LogPile(second_cfg)
    assert cast(Log, first.assets["named"]).length == 2.0
    assert cast(Log, second.assets["named"]).length == 4.0
    assert cfg.to_dict() == original
    assert cast(WoodLogCfg, second_cfg.rigid_bodies["named"]).composite.segment_bends is None


def test_explicit_mapping_survives_nested_hydra_and_yaml_environment_round_trip(application):
    template = CompositeOverrideEnvCfg()
    template.scene.log_pile = LogPileCfg(
        rigid_bodies={
            "z_hex": HexagonalLogCfg(
                length=2.0,
                pose=((0.0, 0.0, 0.0, 1.0), (1.0, 2.0, 3.0)),
                composite=CompositeGeometryCfg(num_segments=2, segment_bends=((0.1, 0.2), (0.0, -0.1))),
            ),
            "a_square": SquareLogCfg(
                length=3.0,
                pose=((0.0, 0.0, 0.0, 1.0), (4.0, 5.0, 6.0)),
            ),
        },
        position=(10.0, 20.0, 30.0),
        yaw=0.3,
    )
    env_cfg = template.copy()
    hydra_cfg = OmegaConf.create({"env": env_cfg.to_dict()})
    overrides = OmegaConf.from_dotlist(
        [
            "env.scene.log_pile.rigid_bodies.z_hex.length=4.0",
            "env.scene.log_pile.rigid_bodies.z_hex.composite.taper_ratio=0.8",
            "env.scene.log_pile.rigid_bodies.a_square.diameter=0.6",
        ]
    )
    merged = OmegaConf.to_container(OmegaConf.merge(hydra_cfg, overrides), resolve=True)
    assert isinstance(merged, dict)
    env_cfg.from_dict(merged["env"])
    env_cfg.validate()
    expected = LogPile(env_cfg.scene.log_pile)

    saved = yaml.safe_load(OmegaConf.to_yaml(OmegaConf.create(env_cfg.to_dict())))
    restored_env = template.copy()
    restored_env.from_dict(saved)
    restored_env.validate()
    restored = LogPile(restored_env.scene.log_pile)
    assert list(restored.assets) == ["z_hex", "a_square"]
    assert isinstance(restored_env.scene.log_pile.rigid_bodies["z_hex"], HexagonalLogCfg)
    assert isinstance(restored_env.scene.log_pile.rigid_bodies["a_square"], SquareLogCfg)
    assert cast(Log, restored.assets["z_hex"]).length == 4.0
    assert cast(Log, restored.assets["a_square"]).diameter == 0.6
    for key in expected.assets:
        source, loaded = expected.assets[key], restored.assets[key]
        assert type(loaded) is type(source)
        assert loaded.body.getName() == key
        np.testing.assert_allclose(_geometry_snapshot(loaded), _geometry_snapshot(source), atol=1e-12)
        assert agx.equivalent(loaded.body.getTransform(), source.body.getTransform(), 1e-12)
        loaded.body.setPosition(agx.Vec3(100, 100, 100))
    restored.reset()
    for key in expected.assets:
        assert agx.equivalent(restored.assets[key].body.getTransform(), expected.assets[key].body.getTransform(), 1e-12)


def test_explicit_poses_use_pile_frame_and_preserve_identity_pose(application):
    pile = LogPile(
        LogPileCfg(
            position=(10.0, 20.0, 30.0),
            yaw=math.pi / 2,
            sigma_pos=10.0,
            sigma_rot=1.0,
            rigid_bodies={
                "Log_00000": HexagonalLogCfg(
                    pose=((math.sin(math.pi / 4), 0.0, 0.0, math.cos(math.pi / 4)), (1.0, 2.0, 3.0)),
                    composite=CompositeGeometryCfg(num_segments=8),
                ),
                "Log_00001": OctagonalLogCfg(
                    pose=((0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0)), composite=CompositeGeometryCfg(num_segments=8)
                ),
            },
        )
    )
    first, identity = pile.logs
    assert tuple(first.body.getPosition()) == pytest.approx((8.0, 21.0, 33.0))
    rotation = first.body.getRotation()
    assert tuple(rotation * agx.Vec3.X_AXIS()) == pytest.approx((0.0, 1.0, 0.0))
    assert tuple(rotation * agx.Vec3.Y_AXIS()) == pytest.approx((0.0, 0.0, 1.0))
    assert tuple(identity.body.getPosition()) == pytest.approx((10.0, 20.0, 30.0))
    assert tuple(identity.body.getRotation() * agx.Vec3.X_AXIS()) == pytest.approx((0.0, 1.0, 0.0))


def test_reset_reapplies_fixed_poses_and_resamples_only_generated_logs(application, monkeypatch):
    pile = LogPile(
        LogPileCfg(
            position=(0.0, 0.0, 0.0),
            yaw=0.0,
            sigma_pos=1.0,
            sigma_rot=0.5,
            rigid_bodies={
                "Log_00000": HexagonalLogCfg(
                    pose=((0.0, 0.0, 0.0, 1.0), (1.0, 2.0, 10.0)), composite=CompositeGeometryCfg(num_segments=8)
                ),
                "Log_00001": OctagonalLogCfg(diameter=0.4, composite=CompositeGeometryCfg(num_segments=8)),
            },
        )
    )
    fixed, generated = pile.logs
    for log in pile:
        log.body.setPosition(agx.Vec3(100, 100, 100))
        log.body.setVelocity(agx.Vec3(1, 2, 3))
        log.body.setAngularVelocity(agx.Vec3(3, 2, 1))
    for value in (0.25, 0.75):
        monkeypatch.setattr(np.random, "rand", lambda *size: np.full(size, value) if size else value)
        pile.reset()
        assert tuple(fixed.body.getPosition()) == pytest.approx((1.0, 2.0, 10.0))
        assert tuple(generated.body.getPosition()) == pytest.approx((2 * value - 1, 2 * value - 1, 0.2))
        assert tuple(fixed.body.getRotation() * agx.Vec3.X_AXIS()) == pytest.approx((1.0, 0.0, 0.0))
        for log in pile:
            assert log.body.getVelocity().length() == 0.0
            assert log.body.getAngularVelocity().length() == 0.0
    assert pile.logs == [fixed, generated]


def test_fixed_poses_follow_pile_translation_and_rotation_on_reset(application):
    pile = LogPile(
        LogPileCfg(
            position=(1.0, 2.0, 0.0),
            yaw=0.0,
            rigid_bodies={
                "Log_00000": HexagonalLogCfg(
                    pose=((math.sin(0.2), 0.0, 0.0, math.cos(0.2)), (1.0, 0.0, 0.0)),
                    composite=CompositeGeometryCfg(num_segments=8),
                )
            },
        )
    )
    pile.translate((2.0, 3.0, 1.0))
    pile.rotate(math.pi / 2)
    log = pile.logs[0]
    before = log.body.getTransform()
    assert tuple(log.body.getPosition()) == pytest.approx((3.0, 6.0, 1.0))
    pile.reset()
    assert agx.equivalent(log.body.getTransform(), before, 1e-12)


def test_template_mode_retains_default_count(application):
    pile = LogPile(LogPileCfg(wood_log_cfg=HexagonalLogCfg(composite=CompositeGeometryCfg(num_segments=8))))
    assert len(pile) == 3


@pytest.mark.parametrize("num_logs", [1, 3, 100])
def test_explicit_mapping_overrides_num_logs(application, num_logs):
    cfg = LogPileCfg(
        rigid_bodies={"first": CylinderLogCfg(), "second": SquareLogCfg()},
        num_logs=num_logs,
    )
    cfg.validate()
    pile = LogPile(cfg)
    assert len(pile) == 2
    assert list(pile.assets) == ["first", "second"]
    assert cfg.num_logs == num_logs


def test_template_pile_construction_preserves_caller_config_for_reuse(application):
    cfg = LogPileCfg(wood_log_cfg=CylinderLogCfg(length=2.0, diameter=0.4), num_logs=2)
    first = LogPile(cfg)
    assert first.cfg is not cfg
    first.cfg.validate()
    assert first.cfg.rigid_bodies == {}
    assert cfg.rigid_bodies == {}

    second_cfg = cfg.replace(num_logs=5)
    assert second_cfg.wood_log_cfg is not None
    second_cfg.wood_log_cfg.length = 3.0
    second_cfg.wood_log_cfg.diameter = 0.6
    second = LogPile(second_cfg)

    assert second_cfg.rigid_bodies == {}
    assert len(first) == 2
    assert all(log.length == 2.0 and log.diameter == 0.4 for log in first)
    assert len(second) == 5
    assert all(log.length == 3.0 and log.diameter == 0.6 for log in second)


def test_log_config_with_numeric_pose_can_be_copied_without_aliasing():
    cfg = LogPileCfg(
        rigid_bodies={
            "Log_00000": HexagonalLogCfg(
                pose=((0.0, 0.0, 0.0, 1.0), (1.0, 2.0, 3.0)), composite=CompositeGeometryCfg(num_segments=8)
            )
        }
    )
    copied = cfg.copy()
    assert cfg.rigid_bodies and copied.rigid_bodies
    original_log_cfg = cast(WoodLogCfg, cfg.rigid_bodies["Log_00000"])
    copied_log_cfg = cast(WoodLogCfg, copied.rigid_bodies["Log_00000"])
    original_pose, copied_pose = original_log_cfg.pose, copied_log_cfg.pose
    assert original_pose is not None and copied_pose is not None
    copied_log_cfg.pose = (copied_pose[0], (4.0, 5.0, 6.0))
    assert tuple(original_pose[1]) == pytest.approx((1.0, 2.0, 3.0))
    assert copied_log_cfg.pose[1] == pytest.approx((4.0, 5.0, 6.0))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({}, "requires wood_log_cfg or non-empty rigid_bodies"),
        ({"rigid_bodies": {}}, "non-empty rigid_bodies"),
        ({"rigid_bodies": {"log": WoodLogCfg()}, "wood_log_cfg": WoodLogCfg()}, "cannot be combined"),
        ({"wood_log_cfg": WoodLogCfg(), "num_logs": None}, "positive integer"),
        ({"wood_log_cfg": WoodLogCfg(), "num_logs": 0}, "positive integer"),
        ({"wood_log_cfg": WoodLogCfg(), "num_logs": 1.5}, "positive integer"),
        ({"rigid_bodies": {"invalid": RigidBodyCfg(class_type=RigidBody, material_name="wood")}}, "WoodLogCfg"),
        ({"rigid_bodies": {"invalid": WoodLogCfg().to_dict()}}, "WoodLogCfg"),
        ({"rigid_bodies": {"invalid": WoodLogCfg(class_type=cast(type[Log], RigidBody))}}, "construct Log objects"),
        ({"wood_log_cfg": WoodLogCfg(pose=((0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0)))}, "individual log poses"),
    ],
)
def test_log_pile_configuration_rejects_ambiguous_modes(kwargs, message):
    with pytest.raises(ValueError, match=message):
        LogPileCfg(**kwargs).validate()


@pytest.mark.parametrize(
    "pose",
    [
        ((0.0, 0.0, 0.0, 1.0), (float("nan"), 0.0, 0.0)),
        ((0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        ((0.0, 0.0, 0.0, float("inf")), (0.0, 0.0, 0.0)),
        ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        ((0.0, 0.0, 0.0, 1.0), (0.0, 0.0)),
        ((0.0, 0.0, 0.0, 2.0), (0.0, 0.0, 0.0)),
    ],
)
def test_log_configuration_rejects_invalid_pose(pose):
    with pytest.raises(ValueError, match="pose"):
        LogPileCfg(rigid_bodies={"Log_00000": WoodLogCfg(pose=pose)}).validate()


@pytest.mark.parametrize("has_default_pose", [False, True])
def test_numeric_pose_survives_hydra_and_yaml_round_trip(application, has_default_pose):
    pose = ((math.sin(0.2), 0.0, 0.0, math.cos(0.2)), (1.0, 2.0, 3.0))
    cfg = LogPileCfg(
        rigid_bodies={"Log_00000": HexagonalLogCfg(pose=pose)}, position=(10.0, 20.0, 30.0), yaw=math.pi / 2
    )
    source = LogPile(cfg)
    # Use the properties decoder too: snapshots must produce config-safe poses.
    decoded = WoodLogCfg.from_properties(source.logs[0].get_properties())
    assert decoded.pose is not None
    hydra_cfg = OmegaConf.create(decoded.to_dict())
    saved = yaml.safe_load(OmegaConf.to_yaml(hydra_cfg))
    assert saved["pose"][0] == pytest.approx(decoded.pose[0])
    assert saved["pose"][1] == pytest.approx(decoded.pose[1])

    restored_cfg = HexagonalLogCfg(pose=pose if has_default_pose else None)
    restored_cfg.from_dict(saved)
    restored_cfg.validate()
    restored = LogPile(LogPileCfg(rigid_bodies={"Log_00000": restored_cfg}, position=(0.0, 0.0, 0.0), yaw=0.0))
    expected = source.logs[0].body.getTransform()
    assert agx.equivalent(restored.logs[0].body.getTransform(), expected, 1e-12)
    restored.logs[0].body.setPosition(agx.Vec3(100, 100, 100))
    restored.reset()
    assert agx.equivalent(restored.logs[0].body.getTransform(), expected, 1e-12)


def test_loaded_and_copied_piles_keep_saved_poses_on_reset(application, tmp_path):
    original = LogPile(
        LogPileCfg(
            position=(3.0, 4.0, 5.0),
            yaw=0.3,
            rigid_bodies={
                "Log_00000": HexagonalLogCfg(
                    pose=((0.0, 0.0, 0.0, 1.0), (1.0, 2.0, 3.0)), composite=CompositeGeometryCfg(num_segments=8)
                ),
                "Log_00001": OctagonalLogCfg(composite=CompositeGeometryCfg(num_segments=8)),
            },
        )
    )
    path = tmp_path / "explicit.bin"
    original.save(path)
    for restored in (LogPile.from_file(path), LogPile.from_list(original.logs)):
        poses = [log.body.getTransform() for log in restored]
        for log in restored:
            log.body.setPosition(agx.Vec3(100, 100, 100))
        restored.reset()
        for log, pose in zip(restored, poses):
            assert agx.equivalent(log.body.getTransform(), pose, 1e-12)


def test_log_cfg_from_properties_needs_no_active_simulation(monkeypatch):
    properties = {
        "log_type_int": LOG_TYPES[HexagonalLog],
        "length": 3.0,
        "diameter": 0.5,
        "color": [0.1, 0.2, 0.3],
        "num_segments": 2,
        "bend_angle_sigma": 0.1,
        "taper_ratio": 0.9,
        "segment_bends": [[0.1, 0.2], [0.3, 0.4]],
        "transform": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 2, 3, 1],
    }
    before = copy.deepcopy(properties)

    def reject_construction(*args, **kwargs):
        pytest.fail("Decoding a config must not construct a simulation asset.")

    monkeypatch.setattr(HexagonalLog, "__init__", reject_construction)
    cfg = WoodLogCfg.from_properties(properties)

    assert cfg.class_type is HexagonalLog
    assert type(cfg) is HexagonalLogCfg
    assert (cfg.length, cfg.diameter) == (3.0, 0.5)
    assert cfg.color == (0.1, 0.2, 0.3)
    assert (
        _composite_geometry(cfg).num_segments,
        _composite_geometry(cfg).bend_angle_sigma,
        _composite_geometry(cfg).taper_ratio,
    ) == (2, 0.1, 0.9)
    assert _composite_geometry(cfg).segment_bends == ((0.1, 0.2), (0.3, 0.4))
    assert cfg.pose is not None
    assert tuple(cfg.pose[1]) == pytest.approx((1.0, 2.0, 3.0))
    assert cfg.init_state.pos == pytest.approx((1.0, 2.0, 3.0))
    assert cfg.init_state.rot == pytest.approx((0.0, 0.0, 0.0, 1.0))
    assert tuple(agx.Quat(*cfg.pose[0]) * agx.Vec3.X_AXIS()) == pytest.approx((1.0, 0.0, 0.0))
    assert properties == before
    cfg.color = (0.9, 0.2, 0.3)
    assert properties["color"] == [0.1, 0.2, 0.3]


def test_log_cfg_from_properties_recreates_log_in_scene(application, log_type, monkeypatch):
    original = log_type(_composite_cfg_type(log_type)(composite=CompositeGeometryCfg(num_segments=3, taper_ratio=0.8)))
    pose = agx.AffineMatrix4x4(agx.Quat(0.4, agx.Vec3.X_AXIS()), agx.Vec3(2, 3, 4))
    original.set_pose(pose)
    properties = original.get_properties()
    cfg = WoodLogCfg.from_properties(properties).replace(name="restored")

    def reject_resampling(*args, **kwargs):
        pytest.fail("Scene construction must reuse the saved segment bends.")

    monkeypatch.setattr(np.random, "normal", reject_resampling)
    standalone = cfg.class_type(cfg.copy())
    assert agx.equivalent(standalone.body.getTransform(), pose, 1e-12)
    pile = LogPile(LogPileCfg(rigid_bodies={"Log_00000": cfg}, position=(0.0, 0.0, 0.0), yaw=0.0))
    restored = pile.logs[0]
    assert restored.body.getName() == "restored"
    assert type(restored) is log_type
    assert agx.equivalent(restored.body.getTransform(), pose, 1e-12)
    np.testing.assert_allclose(_geometry_snapshot(restored), _geometry_snapshot(original), atol=1e-12)
    restored.body.setPosition(agx.Vec3(100, 100, 100))
    pile.reset()
    assert agx.equivalent(restored.body.getTransform(), pose, 1e-12)


@pytest.mark.parametrize("yaw", [math.pi / 2, -0.3])
def test_log_cfg_from_properties_converts_world_pose_to_pile_frame(application, yaw):
    local_rotation = agx.Quat(0.7, agx.Vec3.X_AXIS())
    local_position = agx.Vec3(1, 2, 3)
    frame_rotation = agx.Quat(yaw, agx.Vec3.Z_AXIS())
    frame_position = agx.Vec3(10, 20, 30)
    world_pose = agx.AffineMatrix4x4(
        local_rotation * frame_rotation,
        frame_position + frame_rotation * local_position,
    )
    original = OctagonalLog(OctagonalLogCfg(composite=CompositeGeometryCfg(num_segments=8)))
    original.set_pose(world_pose)
    cfg = WoodLogCfg.from_properties(original.get_properties(), pile_frame=(frame_rotation, frame_position))

    assert cfg.pose is not None
    assert tuple(cfg.pose[1]) == pytest.approx((1.0, 2.0, 3.0))
    for axis in (agx.Vec3.X_AXIS(), agx.Vec3.Y_AXIS(), agx.Vec3.Z_AXIS()):
        assert tuple(agx.Quat(*cfg.pose[0]) * axis) == pytest.approx(tuple(local_rotation * axis))
    restored = LogPile(LogPileCfg(rigid_bodies={"Log_00000": cfg}, position=(10.0, 20.0, 30.0), yaw=yaw))
    assert agx.equivalent(restored.logs[0].body.getTransform(), world_pose, 1e-12)


def test_log_cfg_from_properties_can_use_generated_placement(application, log_type):
    original = log_type(_composite_cfg_type(log_type)(composite=CompositeGeometryCfg(num_segments=8)))
    original.body.setPosition(agx.Vec3(100, 100, 100))
    cfg = WoodLogCfg.from_properties(original.get_properties(), restore_pose=False)
    assert cfg.pose is None
    pile = LogPile(LogPileCfg(rigid_bodies={"Log_00000": cfg}, position=(0.0, 0.0, 0.0), yaw=0.0))
    assert tuple(pile.logs[0].body.getPosition()) == pytest.approx((0.0, 0.0, cfg.diameter / 2))
    np.testing.assert_allclose(_geometry_snapshot(pile.logs[0]), _geometry_snapshot(original), atol=1e-12)


def test_initial_log_properties_refresh_after_reset_and_survive_movement(application, log_type):
    pile = LogPile(
        LogPileCfg(
            wood_log_cfg=_composite_cfg_type(log_type)(composite=CompositeGeometryCfg(num_segments=8)),
            num_logs=3,
            sigma_pos=1.0,
            sigma_rot=0.5,
        )
    )
    initial = [log.get_properties() for log in pile]
    assert pile.initial_log_properties == initial

    pile.translate((100.0, 200.0, 300.0))
    pile.rotate(0.5)
    assert [log.get_properties() for log in pile] != initial
    assert pile.initial_log_properties == initial

    pile.reset()
    latest = [log.get_properties() for log in pile]
    assert latest != initial
    assert pile.initial_log_properties == latest
    pile.logs[0].body.setPosition(agx.Vec3(1000, 1000, 1000))
    assert pile.initial_log_properties == latest

    pile.reset()
    assert pile.initial_log_properties == [log.get_properties() for log in pile]


def test_initial_log_properties_return_independent_nested_copies(application):
    pile = LogPile(
        LogPileCfg(
            wood_log_cfg=HexagonalLogCfg(color=(0.1, 0.2, 0.3), composite=CompositeGeometryCfg(num_segments=8)),
            num_logs=2,
        )
    )
    initial = pile.initial_log_properties
    edited = pile.initial_log_properties
    edited[0]["color"][0] = 0.9
    edited[0]["transform"][12] = 1000.0
    edited[0]["composite"]["segment_bends"] = ((10.0, 10.0),)
    edited.pop()
    assert pile.initial_log_properties == initial
    assert [log.get_properties() for log in pile] == initial

    # The snapshot must also be independent of mutable state owned by live logs.
    pile.logs[0].cfg.color = (0.8, 0.2, 0.3)
    assert pile.initial_log_properties == initial


def test_initial_randomized_pile_can_be_recreated_from_snapshot(application):
    pile = LogPile(
        LogPileCfg(
            position=(3.0, 4.0, 5.0),
            yaw=0.3,
            sigma_pos=0.2,
            sigma_rot=0.4,
            rigid_bodies={
                "Log_00000": HexagonalLogCfg(
                    length=2.0, composite=CompositeGeometryCfg(num_segments=2, taper_ratio=0.8)
                ),
                "Log_00001": OctagonalLogCfg(
                    length=3.0, composite=CompositeGeometryCfg(num_segments=3, taper_ratio=0.9)
                ),
            },
        )
    )
    pile.reset()
    assert pile.initial_log_properties == [log.get_properties() for log in pile]
    geometry = [_geometry_snapshot(log) for log in pile]
    # Exercise JSON persistence as a caller would when exporting a configuration.
    snapshot = json.loads(json.dumps(pile.initial_log_properties))
    pile.translate((100.0, 100.0, 100.0))
    pile.reset()
    recreated = LogPile(
        LogPileCfg(
            rigid_bodies={
                f"Log_{index:05}": WoodLogCfg.from_properties(properties) for index, properties in enumerate(snapshot)
            },
            position=(0.0, 0.0, 0.0),
            yaw=0.0,
        )
    )
    for index, (log, properties) in enumerate(zip(recreated, snapshot)):
        assert type(log) is LOG_TYPES_INV[properties["log_type_int"]]
        assert log.length == properties["length"]
        assert log.diameter == properties["diameter"]
        assert log.cfg.color == tuple(properties["color"])
        pose = agx.AffineMatrix4x4(*properties["transform"])
        assert agx.equivalent(log.body.getTransform(), pose, 1e-12)
        np.testing.assert_allclose(_geometry_snapshot(log), geometry[index], atol=1e-12)


def test_initial_log_properties_of_loaded_and_copied_piles_match_restored_state(application, tmp_path):
    source = HexagonalLog(HexagonalLogCfg(composite=CompositeGeometryCfg(num_segments=8)))
    source.set_pose(agx.AffineMatrix4x4(agx.Quat(0.37, agx.Vec3.X_AXIS()), agx.Vec3(1, 2, 3)))
    copied = LogPile.from_list([source])
    path = tmp_path / "snapshot.bin"
    copied.save(path)
    loaded = LogPile.from_file(path)
    for pile in (copied, loaded):
        initial = [log.get_properties() for log in pile]
        assert pile.initial_log_properties == initial
        assert agx.equivalent(pile.logs[0].body.getTransform(), source.body.getTransform(), 1e-12)
        pile.translate((1.0, 2.0, 3.0))
        translated_pose = pile.logs[0].body.getTransform()
        pile.reset()
        assert pile.initial_log_properties == [log.get_properties() for log in pile]
        assert agx.equivalent(pile.logs[0].body.getTransform(), translated_pose, 1e-12)


@pytest.mark.parametrize(
    ("cfg_type", "log_class"),
    [
        (CylinderLogCfg, CylinderLog),
        (SquareLogCfg, SquareLog),
        (MultiSquareLogCfg, MultiSquareLog),
        (MultiSkewLogCfg, MultiSkewLog),
        (HexagonalLogCfg, HexagonalLog),
        (OctagonalLogCfg, OctagonalLog),
        (MeshLogCfg, MeshLog),
        (RandomDiameterLogCfg, RandomDiameterLog),
    ],
)
def test_log_config_selects_its_asset_class(cfg_type, log_class):
    cfg = cfg_type()
    assert cfg.class_type is log_class
    assert LOG_CFG_TYPES[log_class] is cfg_type
    assert type(cfg.copy()) is cfg_type


@pytest.mark.parametrize(
    ("cfg_type", "specific_fields"),
    [
        (CylinderLogCfg, set()),
        (SquareLogCfg, set()),
        (MultiSquareLogCfg, {"num_boxes"}),
        (MultiSkewLogCfg, {"num_boxes", "skew"}),
        (CompositeGeometryCfg, {"num_segments", "bend_angle_sigma", "taper_ratio", "segment_bends"}),
        (HexagonalLogCfg, set()),
        (OctagonalLogCfg, set()),
        (MeshLogCfg, {"log_mesh", "mesh_file"}),
        (RandomDiameterLogCfg, {"sigma"}),
    ],
)
def test_log_configs_expose_only_relevant_settings(cfg_type, specific_fields):
    common = {field.name for field in fields(WoodLogCfg)}
    actual = {field.name for field in fields(cfg_type)}
    assert actual - common == specific_fields


@pytest.mark.parametrize(
    ("cfg_type", "parameters"),
    [
        (CylinderLogCfg, {"num_segments": 2}),
        (SquareLogCfg, {"mesh_file": "log.obj"}),
        (HexagonalLogCfg, {"skew": 1.3}),
        (MeshLogCfg, {"bend_angle_sigma": 0.1}),
    ],
)
def test_log_configs_reject_unrelated_constructor_settings(cfg_type, parameters):
    with pytest.raises(TypeError):
        cfg_type(**parameters)


@pytest.mark.parametrize(
    "cfg",
    [MultiSquareLogCfg(num_boxes=0), MultiSkewLogCfg(num_boxes=3), MultiSkewLogCfg(num_boxes=0)],
)
def test_multi_box_configs_reject_unsupported_box_counts(cfg):
    with pytest.raises(ValueError, match="num_boxes"):
        cfg.validate()


def test_config_from_properties_rejects_mismatched_concrete_config():
    with pytest.raises(ValueError, match="HexagonalLogCfg.*OctagonalLogCfg"):
        OctagonalLogCfg.from_properties({"log_type_int": LOG_TYPES[HexagonalLog]})


@pytest.fixture(
    params=[
        (CylinderLogCfg, (0, 1, 0), 1),
        (SquareLogCfg, (0, 1, 0), 1),
        (MultiSquareLogCfg, (0, 1, 0), 3),
        (MultiSkewLogCfg, (1, 0, 0), 2),
        (HexagonalLogCfg, (1, 0, 0), 3),
        (OctagonalLogCfg, (1, 0, 0), 4),
        (RandomDiameterLogCfg, (1, 0, 0), 1),
    ],
    ids=["cylinder", "square", "multisquare", "multiskew", "hexagonal", "octagonal", "random_diameter"],
)
def procedural_profile(request):
    cfg_type, axis, shape_count = request.param
    cfg = cfg_type(length=4.0, diameter=0.6)
    if isinstance(cfg, RandomDiameterLogCfg):
        cfg.sigma = 0.0
    return cfg, np.array(axis, dtype=float), shape_count


def test_procedural_profiles_default_to_straight_geometry(application, procedural_profile, monkeypatch):
    cfg, axis, count = procedural_profile

    def reject_bend_sampling(*args, **kwargs):
        pytest.fail("Straight logs must not sample segment bends.")

    monkeypatch.setattr(np.random, "normal", reject_bend_sampling)
    log = cfg.class_type(cfg)
    assert cfg.composite.num_segments == 1
    assert len(_shapes(log)) == count
    assert log.get_properties()["composite"]["num_segments"] == 1
    start, end = log.get_endpoints()
    assert tuple(start) == pytest.approx(-axis * 2)
    assert tuple(end) == pytest.approx(axis * 2)
    for shape in _shapes(log):
        transform = shape.getLocalTransform()
        assert tuple(transform.getTranslate()) == pytest.approx((0.0, 0.0, 0.0))
        assert tuple(transform.getRotate() * agx.Vec3(*axis)) == pytest.approx(axis)


def test_single_unbent_segment_matches_straight_profile(application, procedural_profile):
    cfg, _, _ = procedural_profile
    straight = cfg.class_type(cfg.copy())
    cfg.composite = CompositeGeometryCfg(num_segments=1, bend_angle_sigma=0.0, taper_ratio=1.0)
    segmented = cfg.class_type(cfg)
    np.testing.assert_allclose(_geometry_snapshot(segmented), _geometry_snapshot(straight), atol=1e-12)
    np.testing.assert_allclose(
        [tuple(p) for p in segmented.get_endpoints()], [tuple(p) for p in straight.get_endpoints()], atol=1e-12
    )


@pytest.mark.parametrize("taper_ratio", [0.985, 0.8, 1.0])
def test_single_segment_ignores_bending_and_taper(application, procedural_profile, monkeypatch, taper_ratio):
    cfg, _, _ = procedural_profile
    straight = cfg.class_type(cfg.copy())

    def reject_sampling(*args, **kwargs):
        pytest.fail("A single segment must not sample bends.")

    monkeypatch.setattr(np.random, "normal", reject_sampling)
    cfg.composite = CompositeGeometryCfg(
        num_segments=1,
        bend_angle_sigma=0.5,
        taper_ratio=taper_ratio,
        segment_bends=((0.3, math.pi / 2),),
    )
    log = cfg.class_type(cfg)
    np.testing.assert_allclose(_geometry_snapshot(log), _geometry_snapshot(straight), atol=1e-12)
    np.testing.assert_allclose(
        [tuple(p) for p in log.get_endpoints()], [tuple(p) for p in straight.get_endpoints()], atol=1e-12
    )


def test_all_composite_profiles_follow_bent_centerline_and_stepped_taper(application, procedural_profile):
    cfg, axis, count = procedural_profile
    cfg.composite = CompositeGeometryCfg(
        num_segments=2, taper_ratio=0.8, segment_bends=((0.0, math.pi / 6), (0.0, -math.pi / 12))
    )
    log = cfg.class_type(cfg)
    shapes = _shapes(log)
    assert len(shapes) == count * 2
    endpoint = -axis * 2
    for segment, heading in enumerate((math.pi / 6, math.pi / 12)):
        if axis[0] == 1:
            direction = np.array([math.cos(heading), math.sin(heading), 0.0])
        else:
            direction = np.array([-math.sin(heading), math.cos(heading), 0.0])
        diameter = cfg.diameter * 0.8 ** (segment - 1) * (1 + 0.8) / 2
        center = endpoint + direction
        for index, shape in enumerate(shapes[segment * count : (segment + 1) * count]):
            transform = shape.getLocalTransform()
            assert tuple(transform.getTranslate()) == pytest.approx(center)
            shape_axis = np.array(tuple(transform.getRotate() * agx.Vec3(*axis)))
            assert shape_axis == pytest.approx(direction)
            assert center - shape_axis == pytest.approx(endpoint)
            if isinstance(cfg, CylinderLogCfg):
                assert shape.asCylinder().getRadius() == pytest.approx(diameter / 2)
                assert shape.asCylinder().getHeight() == pytest.approx(2.0)
            else:
                if isinstance(cfg, SquareLogCfg):
                    expected = (diameter / 2, 1.0, diameter / 2)
                elif isinstance(cfg, MultiSquareLogCfg):
                    expected = (diameter / (2 * math.sqrt(2)), 1.0, diameter / (2 * math.sqrt(2)))
                elif isinstance(cfg, MultiSkewLogCfg):
                    half_width = diameter / (2 * math.sqrt(2)) * (cfg.skew if index == 0 else 1)
                    expected = (1.0, half_width, half_width)
                elif isinstance(cfg, RandomDiameterLogCfg):
                    expected = (1.0, diameter / 2, diameter / 2)
                else:
                    expected = _half_extents(cfg.class_type, 2.0, diameter)
                assert tuple(shape.asBox().getHalfExtents()) == pytest.approx(expected)
        endpoint += 2 * direction
    assert tuple(log.get_endpoints()[0]) == pytest.approx(-axis * 2)
    assert tuple(log.get_endpoints()[1]) == pytest.approx(endpoint)
    log.set_pose(agx.AffineMatrix4x4(agx.Quat(math.pi / 2, agx.Vec3.Z_AXIS()), agx.Vec3(1, 2, 3)))
    assert tuple(log.get_endpoints()[1]) == pytest.approx((1 - endpoint[1], 2 + endpoint[0], 3 + endpoint[2]))


@pytest.mark.parametrize("use_composite", [False, True], ids=["straight", "composite"])
def test_all_profiles_round_trip_geometry_mode_and_sampled_bends(
    application, procedural_profile, use_composite, monkeypatch, tmp_path
):
    cfg, _, _ = procedural_profile
    if use_composite:
        cfg.composite = CompositeGeometryCfg(num_segments=3, taper_ratio=0.9, bend_angle_sigma=0.1)
    source = cfg.class_type(cfg)
    source.set_pose(agx.AffineMatrix4x4(agx.Quat(0.4, agx.Vec3.X_AXIS()), agx.Vec3(1, 2, 3)))
    properties = json.loads(json.dumps(source.get_properties()))

    def reject_bend_sampling(*args, **kwargs):
        pytest.fail("Reconstruction must reuse saved bends or retain straight geometry.")

    monkeypatch.setattr(np.random, "normal", reject_bend_sampling)
    decoded = WoodLogCfg.from_properties(properties)
    assert isinstance(decoded, WoodLogCfg)
    assert (decoded.composite.num_segments > 1) == use_composite
    direct = Log.from_properties(properties)
    pile = LogPile.from_list([source])
    path = tmp_path / "profile.bin"
    pile.save(path)
    assert struct.unpack("<I", path.read_bytes()[8:12])[0] == 2
    loaded = LogPile.from_file(path)
    for restored in (direct, pile.logs[0], loaded.logs[0]):
        assert type(restored) is type(source)
        np.testing.assert_allclose(_geometry_snapshot(restored), _geometry_snapshot(source), atol=1e-12)
        assert agx.equivalent(restored.body.getTransform(), source.body.getTransform(), 1e-12)
        np.testing.assert_allclose(
            [tuple(p) for p in restored.get_endpoints()], [tuple(p) for p in source.get_endpoints()], atol=1e-12
        )


def test_mesh_configs_do_not_accept_composite_geometry():
    cfg = MeshLogCfg(composite=CompositeGeometryCfg(num_segments=8))
    with pytest.raises(ValueError, match="does not support composite"):
        cfg.validate()
    with pytest.raises(ValueError, match="does not support composite"):
        MeshLog(cfg)


def test_nested_hydra_override_enables_updates_and_disables_composite_geometry(application):
    env_cfg = CompositeOverrideEnvCfg()
    hydra_cfg = OmegaConf.create({"env": env_cfg.to_dict()})
    override = OmegaConf.from_dotlist(
        [
            "env.scene.log_pile.wood_log_cfg.composite.num_segments=2",
            "env.scene.log_pile.wood_log_cfg.composite.bend_angle_sigma=0.0",
        ]
    )
    merged = OmegaConf.to_container(OmegaConf.merge(hydra_cfg, override), resolve=True)
    assert isinstance(merged, dict)
    env_cfg.from_dict(merged["env"])
    log_cfg = env_cfg.scene.log_pile.wood_log_cfg
    assert log_cfg is not None
    composite = _composite_geometry(log_cfg)
    assert composite.num_segments == 2
    assert composite.taper_ratio == CompositeGeometryCfg().taper_ratio
    env_cfg.scene.log_pile.validate()
    assert len(_shapes(LogPile(env_cfg.scene.log_pile.copy()).logs[0])) == 2

    # YAML playback updates the existing one-segment config from a straight default.
    saved = yaml.safe_load(OmegaConf.to_yaml(OmegaConf.create(env_cfg.to_dict())))
    restored = CompositeOverrideEnvCfg()
    restored.from_dict(saved)
    restored_log_cfg = restored.scene.log_pile.wood_log_cfg
    assert restored_log_cfg is not None
    assert _composite_geometry(restored_log_cfg).num_segments == 2

    env_cfg.from_dict({"scene": {"log_pile": {"wood_log_cfg": {"composite": {"num_segments": 4}}}}})
    assert log_cfg.composite is composite
    assert composite.num_segments == 4
    env_cfg.from_dict({"scene": {"log_pile": {"wood_log_cfg": {"composite": {"num_segments": 1}}}}})
    assert log_cfg.composite is composite
    assert composite.num_segments == 1
    assert composite.taper_ratio == CompositeGeometryCfg().taper_ratio
    assert len(_shapes(LogPile(env_cfg.scene.log_pile.copy()).logs[0])) == 1
    env_cfg.from_dict({"scene": {"log_pile": {"wood_log_cfg": {"composite": {"num_segments": 4}}}}})
    assert len(_shapes(LogPile(env_cfg.scene.log_pile.copy()).logs[0])) == 4


def test_mesh_config_accepts_disabled_composite_geometry():
    cfg = MeshLogCfg()
    cfg.validate()
    assert cfg.composite.num_segments == 1


@pytest.mark.parametrize("num_segments", [0, -1, 1.5, None])
def test_mesh_config_rejects_invalid_segment_count(num_segments):
    cfg = MeshLogCfg(composite=CompositeGeometryCfg(num_segments=num_segments))
    with pytest.raises(ValueError, match="num_segments"):
        cfg.validate()


def test_saved_mesh_properties_reject_enabled_composite_before_construction():
    properties = {
        "log_type_int": LOG_TYPES[MeshLog],
        "length": 3.0,
        "diameter": 0.4,
        "color": [0.4, 0.2, 0.2],
        "transform": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
        "composite": {
            "num_segments": 2,
            "bend_angle_sigma": 0.0,
            "taper_ratio": 1.0,
            "segment_bends": [[0.0, 0.0], [0.0, 0.0]],
        },
    }
    with pytest.raises(ValueError, match="does not support composite"):
        WoodLogCfg.from_properties(properties)
    with pytest.raises(ValueError, match="does not support composite"):
        Log.from_properties(properties)


def test_version_one_flat_composite_records_still_restore_geometry(application, log_type, tmp_path):
    cfg = _composite_cfg_type(log_type)(composite=CompositeGeometryCfg(num_segments=3, taper_ratio=0.8))
    pile = LogPile(LogPileCfg(rigid_bodies={"Log_00000": cfg}))
    path = tmp_path / "version_one.bin"
    pile.save(path)
    raw = path.read_bytes()
    payload = json.loads(raw[12:])
    record = payload["logs"][0]
    composite = record.pop("composite")
    record.update(composite)
    path.write_bytes(raw[:8] + struct.pack("<I", 1) + json.dumps(payload).encode("utf-8"))
    restored = LogPile.from_file(path).logs[0]
    np.testing.assert_allclose(_geometry_snapshot(restored), _geometry_snapshot(pile.logs[0]), atol=1e-12)
    assert agx.equivalent(restored.body.getTransform(), pile.logs[0].body.getTransform(), 1e-12)


@pytest.mark.parametrize("enabled", [False, True])
def test_version_two_records_without_enabled_flag_restore_geometry(application, log_type, tmp_path, enabled):
    cfg = _composite_cfg_type(log_type)(composite=CompositeGeometryCfg(num_segments=8 if enabled else 1))
    pile = LogPile(LogPileCfg(rigid_bodies={"Log_00000": cfg}))
    path = tmp_path / "old_version_two.bin"
    pile.save(path)
    raw = path.read_bytes()
    payload = json.loads(raw[12:])
    record = payload["logs"][0]
    assert "enabled" not in record["composite"]
    if not enabled:
        record["composite"] = None
    path.write_bytes(raw[:12] + json.dumps(payload).encode("utf-8"))

    restored = LogPile.from_file(path).logs[0]
    assert (restored.cfg.composite.num_segments > 1) == enabled
    np.testing.assert_allclose(_geometry_snapshot(restored), _geometry_snapshot(pile.logs[0]), atol=1e-12)


def test_disabled_composite_settings_are_ignored(application, monkeypatch):
    def reject_sampling(*args, **kwargs):
        pytest.fail("Disabled composite geometry must not sample bends.")

    monkeypatch.setattr(np.random, "normal", reject_sampling)
    cfg = CylinderLogCfg(
        composite=CompositeGeometryCfg(num_segments=1, taper_ratio=0.0, bend_angle_sigma=-0.5, segment_bends=())
    )
    cfg.validate()
    source = CylinderLog(cfg)
    assert len(_shapes(source)) == 1
    properties = source.get_properties()
    assert properties["composite"]["num_segments"] == 1
    restored = Log.from_properties(properties)
    assert restored.cfg.composite.num_segments == 1
    np.testing.assert_allclose(_geometry_snapshot(restored), _geometry_snapshot(source), atol=1e-12)


def test_default_composite_settings_are_independent_between_log_configs():
    first = CylinderLogCfg()
    second = CylinderLogCfg()
    first.composite.num_segments = 2
    assert second.composite.num_segments == 1

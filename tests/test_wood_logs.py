"""Geometry and persistence contracts for segmented wood logs."""

import copy
import json
import math
import pickle
import random
import struct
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
from agxcave.agxenvs.assets.wood_logs.wood_log import (
    LOG_TYPES,
    LOG_TYPES_INV,
    LOGS,
    CylinderLog,
    Log,
    MeshLog,
    SquareLog,
)
from agxcave.agxenvs.assets.wood_logs.wood_log_cfg import (
    LOG_CFG_TYPES,
    CylinderLogCfg,
    HexagonalLogCfg,
    MeshLogCfg,
    MultiSkewLogCfg,
    MultiSquareLogCfg,
    OctagonalLogCfg,
    SegmentedGeometryCfg,
    SquareLogCfg,
    WoodLogCfg,
)
from agxcave.agxenvs.assets.wood_logs.wood_log_cfg import (
    TestLogCfg as RandomDiameterLogCfg,
)
from agxcave.agxenvs.utils.configclass import ConfigBase, configclass


@configclass
class SegmentedLogOverrideSceneCfg(ConfigBase):
    log_pile: LogPileCfg = LogPileCfg(wood_log_cfg=CylinderLogCfg(), num_logs=1)


@configclass
class SegmentedLogOverrideEnvCfg(ConfigBase):
    scene: SegmentedLogOverrideSceneCfg = SegmentedLogOverrideSceneCfg()


@pytest.fixture(params=[HexagonalLog, OctagonalLog], ids=["hexagonal", "octagonal"])
def log_type(request):
    return request.param


def _segmented_geometry_cfg_type(log_class) -> type[WoodLogCfg]:
    return HexagonalLogCfg if log_class is HexagonalLog else OctagonalLogCfg


def _segmented_geometry(cfg: WoodLogCfg) -> SegmentedGeometryCfg:
    assert cfg.segmented_geometry.num_segments > 1
    return cfg.segmented_geometry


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
        return (diameter / 4, length / 2, diameter * math.sqrt(3) / 4)
    return (diameter / (2 * (1 + math.sqrt(2))), length / 2, diameter / 2)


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
    cfg = _segmented_geometry_cfg_type(log_type)(
        length=4.0,
        diameter=0.6,
        segmented_geometry=SegmentedGeometryCfg(num_segments=num_segments, bend_angle_sigma=0.0, taper_ratio=1.0),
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
            assert tuple(transform.getTranslate()) == pytest.approx((0.0, center_x, 0.0))
            rotation = transform.getRotate()
            assert tuple(rotation * agx.Vec3.Y_AXIS()) == pytest.approx((0.0, 1.0, 0.0))
            angle = index * math.pi / count
            assert tuple(rotation * agx.Vec3.X_AXIS()) == pytest.approx((math.cos(angle), 0.0, -math.sin(angle)))
    start, end = log.get_endpoints()
    assert tuple(start) == pytest.approx((0.0, -cfg.length / 2, 0.0))
    assert tuple(end) == pytest.approx((0.0, cfg.length / 2, 0.0))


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
def test_invalid_segmented_geometry_configuration(field, value):
    cfg = SegmentedGeometryCfg(**{"num_segments": 8, field: value})
    with pytest.raises(ValueError, match=field):
        cfg.validate()


def test_log_construction_validates_segmented_geometry_configuration():
    cfg = CylinderLogCfg(segmented_geometry=SegmentedGeometryCfg(num_segments=0))
    with pytest.raises(ValueError, match="num_segments"):
        CylinderLog(cfg)


def test_log_pile_seed_reproduces_logs_without_changing_global_random_state(application):
    cfg = LogPileCfg(
        wood_log_cfg=RandomDiameterLogCfg(
            sigma=0.3,
            segmented_geometry=SegmentedGeometryCfg(num_segments=4, bend_angle_sigma=0.1),
        ),
        num_logs=3,
        sigma_pos=0.2,
        sigma_rot=0.3,
        seed=1234,
    )
    numpy_state = pickle.dumps(np.random.get_state())
    python_state = random.getstate()

    first = LogPile(cfg)
    assert pickle.dumps(np.random.get_state()) == numpy_state
    assert random.getstate() == python_state

    second = LogPile(cfg)
    assert random.getstate() == python_state
    assert pickle.dumps(np.random.get_state()) == numpy_state
    for first_log, second_log in zip(first, second):
        assert first_log.get_properties() == second_log.get_properties()
        np.testing.assert_allclose(_geometry_snapshot(first_log), _geometry_snapshot(second_log), atol=1e-12)

    different = LogPile(cfg.replace(seed=1235))
    assert any(
        not np.allclose(_geometry_snapshot(first_log), _geometry_snapshot(other_log))
        for first_log, other_log in zip(first, different)
    )


@pytest.mark.parametrize("seed", [-1, 1.5, True])
def test_log_pile_rejects_invalid_seed(seed):
    cfg = LogPileCfg(wood_log_cfg=SquareLogCfg(), seed=seed)
    with pytest.raises(ValueError, match="seed"):
        cfg.validate()


def test_log_geometry_is_reproducible_with_seed(application):
    cfg = HexagonalLogCfg(segmented_geometry=SegmentedGeometryCfg(num_segments=8, bend_angle_sigma=0.1))
    np.random.seed(17)
    first = HexagonalLog(cfg.copy())
    np.random.seed(17)
    second = HexagonalLog(cfg.copy())
    np.random.seed(18)
    different = HexagonalLog(cfg.copy())
    np.testing.assert_allclose(_geometry_snapshot(first), _geometry_snapshot(second))
    np.testing.assert_allclose([tuple(p) for p in first.get_endpoints()], [tuple(p) for p in second.get_endpoints()])
    assert not np.allclose(_geometry_snapshot(first), _geometry_snapshot(different))


def test_log_type_registration(log_type):
    name, type_id = ("hexagonal", 6) if log_type is HexagonalLog else ("octagonal", 7)
    assert LOGS[name] is log_type
    assert LOG_TYPES[log_type] == type_id
    assert LOG_TYPES_INV[type_id] is log_type
    assert len(set(LOG_TYPES.values())) == len(LOG_TYPES)


def test_log_pile_constructs_segmented_geometrys(application, log_type):
    pile = LogPile(
        LogPileCfg(
            num_logs=3,
            wood_log_cfg=_segmented_geometry_cfg_type(log_type)(
                segmented_geometry=SegmentedGeometryCfg(num_segments=2, bend_angle_sigma=0.0)
            ),
        )
    )
    assert len(pile.logs) == 3
    assert len(pile.assets) == len(pile.bodies) == 3
    for log in pile:
        assert type(log) is log_type
        assert len(_shapes(log)) == 2 * _shapes_per_segment(log_type)
        assert log.body.getGeometries()[0].getMaterial().getName() == "LogMaterial"


@pytest.mark.parametrize("segment_bends", [(), ((0.0,), (0.0,)), ((0.0, 0.0), (float("nan"), 0.0))])
def test_invalid_saved_segment_bends(segment_bends):
    cfg = SegmentedGeometryCfg(num_segments=2, segment_bends=segment_bends)
    with pytest.raises(ValueError, match="segment_bends"):
        cfg.validate()


def test_explicit_segment_bends_override_sampling(application, log_type, monkeypatch):
    def reject_resampling(*args, **kwargs):
        pytest.fail("Explicit segment bends must not sample random angles.")

    monkeypatch.setattr(np.random, "normal", reject_resampling)
    cfg = _segmented_geometry_cfg_type(log_type)(
        length=2.0,
        segmented_geometry=SegmentedGeometryCfg(num_segments=2, segment_bends=((0.0, math.pi / 2), (0.0, 0.0))),
    )
    log = log_type(cfg)
    start, end = log.get_endpoints()
    assert tuple(start) == pytest.approx((0.0, -1.0, 0.0))
    assert tuple(end) == pytest.approx((-2.0, -1.0, 0.0))
    assert log.get_properties()["segmented_geometry"]["segment_bends"] == _segmented_geometry(cfg).segment_bends


def test_save_load_preserves_mixed_pile_after_shuffle(application, tmp_path, monkeypatch):
    # Force a nonidentity shuffle so positional zips cannot silently pass.
    monkeypatch.setattr(random.Random, "shuffle", lambda self, logs: logs.reverse())
    hex_cfg = HexagonalLogCfg(length=2.0, segmented_geometry=SegmentedGeometryCfg(num_segments=2, taper_ratio=0.9))
    oct_cfg = OctagonalLogCfg(length=3.0, segmented_geometry=SegmentedGeometryCfg(num_segments=3, taper_ratio=0.8))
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


def test_load_legacy_fixed_record_file(application, tmp_path):
    legacy_log_type = SquareLog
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
    assert loaded.cfg.segmented_geometry.num_segments == 1
    # Legacy input can be migrated simply by saving the loaded pile.
    migrated = tmp_path / "migrated.bin"
    LogPile.from_list([loaded]).save(migrated)
    assert migrated.read_bytes().startswith(b"AGXCPILE")
    assert type(LogPile.from_file(migrated).logs[0]) is legacy_log_type


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        (b"AGXCPILE" + struct.pack("<I", 1), "Unsupported log pile file version"),
        (b"AGXCPILE" + struct.pack("<I", 99), "Unsupported log pile file version"),
        (b"AGXCPILE\x01", "Truncated log pile file version"),
        (b"", "Truncated legacy log pile header"),
        (struct.pack("<QQQ6f", 0, 0, 1, 0, 0, 0, 0, 0, 0), "Truncated legacy log pile records"),
        (b'AGXCPILE\x02\x00\x00\x00{"header":{"num_logs":1},"logs":[]}', "header count"),
    ],
)
def test_rejects_unsupported_or_truncated_pile_file(tmp_path, contents, message):
    path = tmp_path / "invalid.bin"
    path.write_bytes(contents)
    with pytest.raises(ValueError, match=message):
        load_pile_info(path)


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
    vertices = np.array([tuple(original_mesh.getVertex(index)) for index in range(original_mesh.getNumVertices())])
    assert np.ptp(vertices, axis=0) == pytest.approx((0.4, 2.0, 0.4))
    assert [tuple(point) for point in original.get_endpoints()] == pytest.approx([(0, 1, 0), (0, -1, 0)])
    assert restored_mesh.getNumVertices() == original_mesh.getNumVertices()
    np.testing.assert_allclose(
        [tuple(restored_mesh.getVertex(index)) for index in range(restored_mesh.getNumVertices())],
        [tuple(original_mesh.getVertex(index)) for index in range(original_mesh.getNumVertices())],
    )


def test_set_pose_preserves_velocity(application):
    log = HexagonalLog(HexagonalLogCfg())
    log.body.setVelocity(agx.Vec3(0.1, 0.2, 0.3))
    pose = agx.AffineMatrix4x4(agx.Quat(math.pi / 2, agx.Vec3.Z_AXIS()), agx.Vec3(1, 2, 3))

    log.set_pose(pose)

    assert tuple(log.body.getVelocity()) == pytest.approx((0.1, 0.2, 0.3))


def test_explicit_log_configs_preserve_types_names_and_order(application, monkeypatch):
    monkeypatch.setattr(random.Random, "shuffle", lambda self, logs: logs.reverse())
    configs = [
        HexagonalLogCfg(name="hex", length=2.0, segmented_geometry=SegmentedGeometryCfg(num_segments=2)),
        OctagonalLogCfg(length=3.0, segmented_geometry=SegmentedGeometryCfg(num_segments=3)),
    ]
    pile = LogPile(LogPileCfg(rigid_bodies={f"Log_{index:05}": config for index, config in enumerate(configs)}))
    assert len(pile) == 2
    assert [type(log) for log in pile] == [HexagonalLog, OctagonalLog]
    assert [log.body.getName() for log in pile] == ["hex", "Log_00001"]
    assert [len(_shapes(log)) for log in pile] == [6, 12]
    assert [log.length for log in pile] == [2.0, 3.0]
    assert all(_segmented_geometry(cfg).segment_bends is None for cfg in configs)
    assert configs[1].name is None
    pile.reset()
    assert [log.body.getName() for log in pile] == ["hex", "Log_00001"]


def test_explicit_mapping_keys_identify_assets_independently_of_body_names(application):
    body_name = None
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
            "named": HexagonalLogCfg(length=2.0, segmented_geometry=SegmentedGeometryCfg(num_segments=8)),
        }
    )
    original = cfg.to_dict()
    first = LogPile(cfg)
    cfg.validate()
    assert cfg.to_dict() == original
    assert first.cfg is not cfg
    assert cfg.rigid_bodies["named"].name is None
    assert cast(WoodLogCfg, cfg.rigid_bodies["named"]).segmented_geometry.segment_bends is None
    assert cast(Log, first.assets["named"]).cfg.segmented_geometry.segment_bends is not None

    second_cfg = cfg.copy()
    cast(WoodLogCfg, second_cfg.rigid_bodies["named"]).length = 4.0
    second = LogPile(second_cfg)
    assert cast(Log, first.assets["named"]).length == 2.0
    assert cast(Log, second.assets["named"]).length == 4.0
    assert cfg.to_dict() == original
    assert cast(WoodLogCfg, second_cfg.rigid_bodies["named"]).segmented_geometry.segment_bends is None


def test_explicit_mapping_survives_nested_hydra_and_yaml_environment_round_trip(application):
    template = SegmentedLogOverrideEnvCfg()
    template.scene.log_pile = LogPileCfg(
        rigid_bodies={
            "z_hex": HexagonalLogCfg(
                length=2.0,
                pose=((0.0, 0.0, 0.0, 1.0), (1.0, 2.0, 3.0)),
                segmented_geometry=SegmentedGeometryCfg(num_segments=2, segment_bends=((0.1, 0.2), (0.0, -0.1))),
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
            "env.scene.log_pile.rigid_bodies.z_hex.segmented_geometry.taper_ratio=0.8",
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
                    segmented_geometry=SegmentedGeometryCfg(num_segments=8),
                ),
                "Log_00001": OctagonalLogCfg(
                    pose=((0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0)),
                    segmented_geometry=SegmentedGeometryCfg(num_segments=8),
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


def test_reset_reapplies_fixed_poses_and_resamples_only_generated_logs(application):
    pile = LogPile(
        LogPileCfg(
            position=(0.0, 0.0, 0.0),
            yaw=0.0,
            sigma_pos=1.0,
            sigma_rot=0.5,
            rigid_bodies={
                "Log_00000": HexagonalLogCfg(
                    pose=((0.0, 0.0, 0.0, 1.0), (1.0, 2.0, 10.0)),
                    segmented_geometry=SegmentedGeometryCfg(num_segments=8),
                ),
                "Log_00001": OctagonalLogCfg(diameter=0.4, segmented_geometry=SegmentedGeometryCfg(num_segments=8)),
            },
        )
    )
    fixed, generated = pile.logs
    for log in pile:
        log.body.setPosition(agx.Vec3(100, 100, 100))
        log.body.setVelocity(agx.Vec3(1, 2, 3))
        log.body.setAngularVelocity(agx.Vec3(3, 2, 1))

    class FixedRng:
        value = 0.0

        def uniform(self, low, high, size=None):
            value = low + (high - low) * self.value
            return np.full(size, value) if size is not None else value

    fixed_rng = FixedRng()
    pile._rng = cast(np.random.Generator, fixed_rng)
    for value in (0.25, 0.75):
        fixed_rng.value = value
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
                    segmented_geometry=SegmentedGeometryCfg(num_segments=8),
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
    pile = LogPile(LogPileCfg(wood_log_cfg=HexagonalLogCfg(segmented_geometry=SegmentedGeometryCfg(num_segments=8))))
    assert len(pile) == 3


def test_explicit_mapping_overrides_num_logs(application):
    cfg = LogPileCfg(
        rigid_bodies={"first": CylinderLogCfg(), "second": SquareLogCfg()},
        num_logs=3,
    )
    cfg.validate()
    pile = LogPile(cfg)
    assert len(pile) == 2
    assert list(pile.assets) == ["first", "second"]
    assert cfg.num_logs == 3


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


def test_log_cfg_from_properties_needs_no_active_simulation(monkeypatch):
    properties = {
        "log_type_int": LOG_TYPES[HexagonalLog],
        "length": 3.0,
        "diameter": 0.5,
        "color": [0.1, 0.2, 0.3],
        "segmented_geometry": {
            "num_segments": 2,
            "bend_angle_sigma": 0.1,
            "taper_ratio": 0.9,
            "segment_bends": [[0.1, 0.2], [0.3, 0.4]],
        },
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
        _segmented_geometry(cfg).num_segments,
        _segmented_geometry(cfg).bend_angle_sigma,
        _segmented_geometry(cfg).taper_ratio,
    ) == (2, 0.1, 0.9)
    assert _segmented_geometry(cfg).segment_bends == ((0.1, 0.2), (0.3, 0.4))
    assert cfg.pose is not None
    assert tuple(cfg.pose[1]) == pytest.approx((1.0, 2.0, 3.0))
    assert cfg.init_state.pos == pytest.approx((1.0, 2.0, 3.0))
    assert cfg.init_state.rot == pytest.approx((0.0, 0.0, 0.0, 1.0))
    assert tuple(agx.Quat(*cfg.pose[0]) * agx.Vec3.X_AXIS()) == pytest.approx((1.0, 0.0, 0.0))
    assert properties == before
    cfg.color = (0.9, 0.2, 0.3)
    assert properties["color"] == [0.1, 0.2, 0.3]


def test_log_cfg_from_properties_recreates_log_in_scene(application, monkeypatch):
    original = HexagonalLog(HexagonalLogCfg(segmented_geometry=SegmentedGeometryCfg(num_segments=3, taper_ratio=0.8)))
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
    assert type(restored) is HexagonalLog
    assert agx.equivalent(restored.body.getTransform(), pose, 1e-12)
    np.testing.assert_allclose(_geometry_snapshot(restored), _geometry_snapshot(original), atol=1e-12)
    restored.body.setPosition(agx.Vec3(100, 100, 100))
    pile.reset()
    assert agx.equivalent(restored.body.getTransform(), pose, 1e-12)


def test_log_cfg_from_properties_converts_world_pose_to_pile_frame(application):
    yaw = math.pi / 2
    local_rotation = agx.Quat(0.7, agx.Vec3.X_AXIS())
    local_position = agx.Vec3(1, 2, 3)
    frame_rotation = agx.Quat(yaw, agx.Vec3.Z_AXIS())
    frame_position = agx.Vec3(10, 20, 30)
    world_pose = agx.AffineMatrix4x4(
        local_rotation * frame_rotation,
        frame_position + frame_rotation * local_position,
    )
    original = OctagonalLog(OctagonalLogCfg(segmented_geometry=SegmentedGeometryCfg(num_segments=8)))
    original.set_pose(world_pose)
    cfg = WoodLogCfg.from_properties(original.get_properties(), pile_frame=(frame_rotation, frame_position))

    assert cfg.pose is not None
    assert tuple(cfg.pose[1]) == pytest.approx((1.0, 2.0, 3.0))
    for axis in (agx.Vec3.X_AXIS(), agx.Vec3.Y_AXIS(), agx.Vec3.Z_AXIS()):
        assert tuple(agx.Quat(*cfg.pose[0]) * axis) == pytest.approx(tuple(local_rotation * axis))
    restored = LogPile(LogPileCfg(rigid_bodies={"Log_00000": cfg}, position=(10.0, 20.0, 30.0), yaw=yaw))
    assert agx.equivalent(restored.logs[0].body.getTransform(), world_pose, 1e-12)


def test_log_cfg_from_properties_can_use_generated_placement(application):
    original = HexagonalLog(HexagonalLogCfg(segmented_geometry=SegmentedGeometryCfg(num_segments=8)))
    original.body.setPosition(agx.Vec3(100, 100, 100))
    cfg = WoodLogCfg.from_properties(original.get_properties(), restore_pose=False)
    assert cfg.pose is None
    pile = LogPile(LogPileCfg(rigid_bodies={"Log_00000": cfg}, position=(0.0, 0.0, 0.0), yaw=0.0))
    assert tuple(pile.logs[0].body.getPosition()) == pytest.approx((0.0, 0.0, cfg.diameter / 2))
    np.testing.assert_allclose(_geometry_snapshot(pile.logs[0]), _geometry_snapshot(original), atol=1e-12)


def test_initial_log_properties_refresh_after_reset_and_survive_movement(application):
    pile = LogPile(
        LogPileCfg(
            wood_log_cfg=HexagonalLogCfg(segmented_geometry=SegmentedGeometryCfg(num_segments=8)),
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
            wood_log_cfg=HexagonalLogCfg(
                color=(0.1, 0.2, 0.3), segmented_geometry=SegmentedGeometryCfg(num_segments=8)
            ),
            num_logs=2,
        )
    )
    initial = pile.initial_log_properties
    edited = pile.initial_log_properties
    edited[0]["color"][0] = 0.9
    edited[0]["transform"][12] = 1000.0
    edited[0]["segmented_geometry"]["segment_bends"] = ((10.0, 10.0),)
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
                    length=2.0, segmented_geometry=SegmentedGeometryCfg(num_segments=2, taper_ratio=0.8)
                ),
                "Log_00001": OctagonalLogCfg(
                    length=3.0, segmented_geometry=SegmentedGeometryCfg(num_segments=3, taper_ratio=0.9)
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


def test_multi_box_configs_reject_unsupported_box_counts():
    cfg = MultiSquareLogCfg(num_boxes=0)
    with pytest.raises(ValueError, match="num_boxes"):
        cfg.validate()


def test_config_from_properties_rejects_mismatched_concrete_config():
    with pytest.raises(ValueError, match="HexagonalLogCfg.*OctagonalLogCfg"):
        OctagonalLogCfg.from_properties({"log_type_int": LOG_TYPES[HexagonalLog]})


@pytest.fixture(
    params=[
        (CylinderLogCfg, (0, 1, 0), 1),
        (SquareLogCfg, (0, 1, 0), 1),
        (MultiSquareLogCfg, (0, 1, 0), 5),
        (MultiSkewLogCfg, (0, 1, 0), 2),
        (HexagonalLogCfg, (0, 1, 0), 3),
        (OctagonalLogCfg, (0, 1, 0), 4),
        (RandomDiameterLogCfg, (0, 1, 0), 1),
    ],
    ids=["cylinder", "square", "multisquare", "multiskew", "hexagonal", "octagonal", "random_diameter"],
)
def procedural_profile(request):
    cfg_type, axis, shape_count = request.param
    cfg = cfg_type(length=4.0, diameter=0.6)
    if isinstance(cfg, MultiSquareLogCfg):
        cfg.num_boxes = 5
    if isinstance(cfg, MultiSkewLogCfg):
        cfg.num_boxes = 2
        cfg.skew = 1.3
    if isinstance(cfg, RandomDiameterLogCfg):
        cfg.sigma = 0.0
    return cfg, np.array(axis, dtype=float), shape_count


def test_procedural_profiles_default_to_straight_geometry(application, procedural_profile, monkeypatch):
    cfg, axis, count = procedural_profile

    def reject_bend_sampling(*args, **kwargs):
        pytest.fail("Straight logs must not sample segment bends.")

    monkeypatch.setattr(np.random, "normal", reject_bend_sampling)
    log = cfg.class_type(cfg)
    assert cfg.segmented_geometry.num_segments == 1
    assert len(_shapes(log)) == count
    assert log.get_properties()["segmented_geometry"]["num_segments"] == 1
    start, end = log.get_endpoints()
    assert tuple(start) == pytest.approx(-axis * 2)
    assert tuple(end) == pytest.approx(axis * 2)
    for shape in _shapes(log):
        transform = shape.getLocalTransform()
        assert tuple(transform.getTranslate()) == pytest.approx((0.0, 0.0, 0.0))
        assert tuple(transform.getRotate() * agx.Vec3(*axis)) == pytest.approx(axis)


def test_single_segment_ignores_bending_and_taper(application, procedural_profile, monkeypatch):
    taper_ratio = 0.985
    cfg, _, _ = procedural_profile
    straight = cfg.class_type(cfg.copy())

    def reject_sampling(*args, **kwargs):
        pytest.fail("A single segment must not sample bends.")

    monkeypatch.setattr(np.random, "normal", reject_sampling)
    cfg.segmented_geometry = SegmentedGeometryCfg(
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


def test_all_segmented_profiles_follow_bent_centerline_and_stepped_taper(application, procedural_profile):
    cfg, axis, count = procedural_profile
    cfg.segmented_geometry = SegmentedGeometryCfg(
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
                    expected = (half_width, 1.0, half_width)
                elif isinstance(cfg, RandomDiameterLogCfg):
                    expected = (diameter / 2, 1.0, diameter / 2)
                else:
                    expected = _half_extents(cfg.class_type, 2.0, diameter)
                assert tuple(shape.asBox().getHalfExtents()) == pytest.approx(expected)
        endpoint += 2 * direction
    assert tuple(log.get_endpoints()[0]) == pytest.approx(-axis * 2)
    assert tuple(log.get_endpoints()[1]) == pytest.approx(endpoint)
    log.set_pose(agx.AffineMatrix4x4(agx.Quat(math.pi / 2, agx.Vec3.Z_AXIS()), agx.Vec3(1, 2, 3)))
    assert tuple(log.get_endpoints()[1]) == pytest.approx((1 - endpoint[1], 2 + endpoint[0], 3 + endpoint[2]))


@pytest.mark.parametrize("use_segmented_geometry", [False, True], ids=["straight", "segmented_geometry"])
def test_all_profiles_round_trip_geometry_mode_and_sampled_bends(
    application, procedural_profile, use_segmented_geometry, monkeypatch, tmp_path
):
    cfg, _, _ = procedural_profile
    if isinstance(cfg, RandomDiameterLogCfg):
        cfg.sigma = 0.15
    if use_segmented_geometry:
        cfg.segmented_geometry = SegmentedGeometryCfg(num_segments=3, taper_ratio=0.9, bend_angle_sigma=0.1)
    source = cfg.class_type(cfg)
    source.set_pose(agx.AffineMatrix4x4(agx.Quat(0.4, agx.Vec3.X_AXIS()), agx.Vec3(1, 2, 3)))
    properties = json.loads(json.dumps(source.get_properties()))

    def reject_bend_sampling(*args, **kwargs):
        pytest.fail("Reconstruction must reuse saved bends or retain straight geometry.")

    monkeypatch.setattr(np.random, "normal", reject_bend_sampling)
    decoded = WoodLogCfg.from_properties(properties)
    assert isinstance(decoded, WoodLogCfg)
    assert LOG_CFG_TYPES[type(source)] is type(decoded)
    assert (decoded.segmented_geometry.num_segments > 1) == use_segmented_geometry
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


def test_mesh_configs_do_not_accept_segmented_geometry():
    cfg = MeshLogCfg(segmented_geometry=SegmentedGeometryCfg(num_segments=8))
    with pytest.raises(ValueError, match="does not support segmented"):
        cfg.validate()
    with pytest.raises(ValueError, match="does not support segmented"):
        MeshLog(cfg)


def test_nested_hydra_override_enables_updates_and_disables_segmented_geometry(application):
    env_cfg = SegmentedLogOverrideEnvCfg()
    hydra_cfg = OmegaConf.create({"env": env_cfg.to_dict()})
    override = OmegaConf.from_dotlist(
        [
            "env.scene.log_pile.wood_log_cfg.segmented_geometry.num_segments=2",
            "env.scene.log_pile.wood_log_cfg.segmented_geometry.bend_angle_sigma=0.0",
        ]
    )
    merged = OmegaConf.to_container(OmegaConf.merge(hydra_cfg, override), resolve=True)
    assert isinstance(merged, dict)
    env_cfg.from_dict(merged["env"])
    log_cfg = env_cfg.scene.log_pile.wood_log_cfg
    assert log_cfg is not None
    segmented_geometry = _segmented_geometry(log_cfg)
    assert segmented_geometry.num_segments == 2
    assert segmented_geometry.taper_ratio == SegmentedGeometryCfg().taper_ratio
    env_cfg.scene.log_pile.validate()
    assert len(_shapes(LogPile(env_cfg.scene.log_pile.copy()).logs[0])) == 2

    # YAML playback updates the existing one-segment config from a straight default.
    saved = yaml.safe_load(OmegaConf.to_yaml(OmegaConf.create(env_cfg.to_dict())))
    restored = SegmentedLogOverrideEnvCfg()
    restored.from_dict(saved)
    restored_log_cfg = restored.scene.log_pile.wood_log_cfg
    assert restored_log_cfg is not None
    assert _segmented_geometry(restored_log_cfg).num_segments == 2

    env_cfg.from_dict({"scene": {"log_pile": {"wood_log_cfg": {"segmented_geometry": {"num_segments": 4}}}}})
    assert log_cfg.segmented_geometry is segmented_geometry
    assert segmented_geometry.num_segments == 4
    env_cfg.from_dict({"scene": {"log_pile": {"wood_log_cfg": {"segmented_geometry": {"num_segments": 1}}}}})
    assert log_cfg.segmented_geometry is segmented_geometry
    assert segmented_geometry.num_segments == 1
    assert segmented_geometry.taper_ratio == SegmentedGeometryCfg().taper_ratio
    assert len(_shapes(LogPile(env_cfg.scene.log_pile.copy()).logs[0])) == 1
    env_cfg.from_dict({"scene": {"log_pile": {"wood_log_cfg": {"segmented_geometry": {"num_segments": 4}}}}})
    assert len(_shapes(LogPile(env_cfg.scene.log_pile.copy()).logs[0])) == 4


def test_mesh_config_rejects_invalid_segment_count():
    cfg = MeshLogCfg(segmented_geometry=SegmentedGeometryCfg(num_segments=0))
    with pytest.raises(ValueError, match="num_segments"):
        cfg.validate()


def test_saved_mesh_properties_reject_enabled_segmented_geometry_before_construction():
    properties = {
        "log_type_int": LOG_TYPES[MeshLog],
        "length": 3.0,
        "diameter": 0.4,
        "color": [0.4, 0.2, 0.2],
        "transform": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
        "segmented_geometry": {
            "num_segments": 2,
            "bend_angle_sigma": 0.0,
            "taper_ratio": 1.0,
            "segment_bends": [[0.0, 0.0], [0.0, 0.0]],
        },
    }
    with pytest.raises(ValueError, match="does not support segmented geometry"):
        WoodLogCfg.from_properties(properties)
    with pytest.raises(ValueError, match="does not support segmented geometry"):
        Log.from_properties(properties)

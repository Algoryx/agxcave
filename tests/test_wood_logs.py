"""Geometry and persistence contracts for segmented wood logs."""

import copy
import json
import math
import pickle
import random
import struct
from collections import Counter
from pathlib import Path
from typing import cast

import agx
import agxCollide
import agxRender
import numpy as np
import pytest
import yaml
from omegaconf import OmegaConf

from agxcave import config_path_utils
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
    MultiSquareLog,
    SquareLog,
    _build_visual_mesh,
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
from agxcave.agxenvs.utils.cleanup import CleanupStack
from agxcave.agxenvs.utils.configclass import ConfigBase, configclass
from agxcave.agxenvs.relaxation_cfg import RelaxationCfg, RelaxedBodyCfg
from agxcave.agxenvs.utils.hydra_utils import hydra_overrides_to_config
from agxcave.cli.play.play_sb3_impl import _load_play_env_cfg, _rehydrate_path_values
from agxcave.cli.train_impl import _cfg_to_yaml_data, _save_resolved_configs


LOG_TEXTURE_FIELDS = (
    "texture_file",
    "normal_texture_file",
    "surface_texture_file",
    "cut_end_texture_file_1",
    "cut_end_texture_file_2",
)


def test_log_texture_paths_survive_saved_config_relocation(monkeypatch, tmp_path):
    @configclass
    class LogTextureEnvCfg(ConfigBase):
        log: CylinderLogCfg = CylinderLogCfg()

    cfg = LogTextureEnvCfg()
    _save_resolved_configs(str(tmp_path), cfg, {})
    saved = cast(dict, yaml.safe_load((tmp_path / "env.yaml").read_text()))
    prefix = "agxcave://agxenvs/assets/wood_logs/textures/"
    assert saved["log"]["texture_file"] == prefix + "pine_bark_diff_2k.jpg"
    assert saved["log"]["normal_texture_file"] == prefix + "pine_bark_nor_gl_2k.jpg"
    assert saved["log"]["surface_texture_file"] == prefix + "pine_bark_arm_2k.jpg"
    assert saved["log"]["cut_end_texture_file_1"] == prefix + "pine_endgrain_01.png"
    assert saved["log"]["cut_end_texture_file_2"] == prefix + "pine_endgrain_02.png"

    relocated_root = tmp_path / "other-installation" / "agxcave"
    monkeypatch.setattr(config_path_utils, "agxcave_package_root", lambda: relocated_root)
    restored = _load_play_env_cfg(str(tmp_path / "model.zip"), LogTextureEnvCfg(), "LogTextureTest-v0")
    textures = relocated_root / "agxenvs/assets/wood_logs/textures"
    assert restored.log.texture_file == textures / "pine_bark_diff_2k.jpg"
    assert restored.log.normal_texture_file == textures / "pine_bark_nor_gl_2k.jpg"
    assert restored.log.surface_texture_file == textures / "pine_bark_arm_2k.jpg"
    assert restored.log.cut_end_texture_file_1 == textures / "pine_endgrain_01.png"
    assert restored.log.cut_end_texture_file_2 == textures / "pine_endgrain_02.png"


@pytest.mark.parametrize("record_style", ["complete", "properties_only", "config_only"])
@pytest.mark.parametrize("path_type", [str, Path])
def test_pile_texture_paths_survive_relocation(sim_ctx, tmp_path, monkeypatch, record_style, path_type):
    cfg = CylinderLogCfg(visible=False)
    original_root = config_path_utils.agxcave_package_root()
    old_root = tmp_path / "old-agxcave"
    new_root = tmp_path / "new-agxcave"
    relative_paths = {}
    config = cfg.to_dict()
    for field in LOG_TEXTURE_FIELDS:
        source = cast(Path, config[field])
        relative = source.relative_to(original_root)
        destination = old_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())
        relative_paths[field] = relative
    # Pass paths directly to the constructor; from_dict() already normalizes strings.
    cfg = CylinderLogCfg(**{field: path_type(old_root / relative) for field, relative in relative_paths.items()})
    assert isinstance(cfg.texture_file, path_type)
    assert sim_ctx.render_interval == 0
    monkeypatch.setattr(config_path_utils, "agxcave_package_root", lambda: old_root)
    with CleanupStack() as cleanup:
        pile = LogPile(LogPileCfg(rigid_bodies={"log": cfg}))
        cleanup.callback(pile.close)
        path = tmp_path / "portable.bin"
        pile.save(path)
        contents = path.read_bytes()
        payload = json.loads(contents[12:])
        record = payload["logs"][0]
        for field, relative in relative_paths.items():
            expected = "agxcave://" + relative.as_posix()
            assert record[field] == expected
            assert record["config"][field] == expected

        old_root.rename(new_root)
        assert not old_root.exists()
        monkeypatch.setattr(config_path_utils, "agxcave_package_root", lambda: new_root)
        if record_style == "properties_only":
            record.pop("config")
        elif record_style == "config_only":
            for field in LOG_TEXTURE_FIELDS:
                record.pop(field)
        path.write_bytes(contents[:12] + json.dumps(payload).encode())
        restored = LogPile.from_file(path)
        cleanup.callback(restored.close)
        loaded_config = restored.logs[0].cfg.to_dict()
        for field, relative in relative_paths.items():
            assert loaded_config[field] == new_root / relative
            assert loaded_config[field].is_file()

        resaved_path = tmp_path / "resaved.bin"
        restored.save(resaved_path)
        resaved = json.loads(resaved_path.read_bytes()[12:])["logs"][0]
        for field, relative in relative_paths.items():
            expected = "agxcave://" + relative.as_posix()
            assert resaved[field] == expected
            assert resaved["config"][field] == expected


@pytest.mark.parametrize("use_config_snapshot", [False, True])
def test_log_reconstruction_preserves_literal_texture_paths(sim_ctx, tmp_path, monkeypatch, use_config_snapshot):
    with CleanupStack() as cleanup:
        source = CylinderLog(CylinderLogCfg(visible=False))
        cleanup.callback(source.close)
        properties = json.loads(json.dumps(source.get_properties()))
        literal_paths = {
            "texture_file": str(tmp_path / "previous-installation" / "bark.jpg"),
            "normal_texture_file": "textures/custom-normal.jpg",
            "surface_texture_file": None,
            "cut_end_texture_file_1": None,
            "cut_end_texture_file_2": str(source.cfg.cut_end_texture_file_2),
        }
        if use_config_snapshot:
            properties["config"].update(literal_paths)
            for field in LOG_TEXTURE_FIELDS:
                properties.pop(field)
        else:
            properties.pop("config")
            properties.update(literal_paths)
        before = copy.deepcopy(properties)
        monkeypatch.setattr(config_path_utils, "agxcave_package_root", lambda: tmp_path / "other-agxcave")
        restored = WoodLogCfg.from_properties(properties).to_dict()
        for field, value in literal_paths.items():
            assert restored[field] == (Path(value) if value is not None else None)
        assert properties == before


@pytest.mark.parametrize("disable_bark", [False, True])
@pytest.mark.parametrize("disable_normal", [False, True])
@pytest.mark.parametrize("disable_surface", [False, True])
def test_log_bark_maps_load_on_native_visuals(application, monkeypatch, disable_bark, disable_normal, disable_surface):
    cfg = CylinderLogCfg(visible=False, texture_scale=(2.0, 3.0))
    expected_normal = "" if disable_bark or disable_normal else str(cfg.normal_texture_file)
    expected_surface = "" if disable_bark or disable_surface else str(cfg.surface_texture_file)
    overrides = []
    if disable_bark:
        overrides.append("texture_file=null")
    if disable_normal:
        overrides.append("normal_texture_file=null")
    if disable_surface:
        overrides.append("surface_texture_file=null")
    cfg.from_dict(cast(dict, OmegaConf.to_container(hydra_overrides_to_config(overrides))))
    with CleanupStack() as cleanup:
        log = CylinderLog(cfg)
        cleanup.callback(log.close)
        visuals = []
        create_mesh_visual = agxRender.createMeshVisual

        def capture_visual(*args):
            visual = create_mesh_visual(*args)
            visuals.append(visual)
            return visual

        monkeypatch.setattr(agxRender, "createMeshVisual", capture_visual)
        cfg.visible = True
        log._create_visual()
        assert len(visuals) == 3
        bark, *ends = visuals
        assert bark.isValid()
        assert agxRender.getBaseColorTexturePath(bark) == ("" if disable_bark else str(cfg.texture_file))
        assert tuple(agxRender.getBaseColor(bark)) == pytest.approx((*cfg.color, 1) if disable_bark else (1, 1, 1, 1))
        assert agxRender.getNormalTexturePath(bark) == expected_normal
        assert agxRender.getSurfaceTexturePath(bark) == expected_surface
        scale = agxRender.getTextureScale(bark)
        assert (scale.x(), scale.y()) == pytest.approx((1, 1) if disable_bark else cfg.texture_scale)
        for end, expected_texture in zip(ends, (cfg.cut_end_texture_file_1, cfg.cut_end_texture_file_2), strict=True):
            texture = agxRender.getBaseColorTexturePath(end)
            assert texture == str(expected_texture)
            assert Path(texture).is_file()
            scale = agxRender.getTextureScale(end)
            assert (scale.x(), scale.y()) == pytest.approx((1, 1))
            assert not agxRender.getNormalTexturePath(end)
            assert not agxRender.getSurfaceTexturePath(end)


@pytest.mark.parametrize(
    ("disable_first", "disable_second"),
    [(True, True), (False, True), (True, False), (False, False)],
    ids=["both-plain", "start-textured", "end-textured", "both-textured"],
)
def test_cut_end_appearance_is_repeatable_without_advancing_random_streams(
    application, monkeypatch, disable_first, disable_second
):
    cfg = CylinderLogCfg(name="repeatable-grain", visible=False)
    overrides = []
    if disable_first:
        overrides.append("cut_end_texture_file_1=null")
    if disable_second:
        overrides.append("cut_end_texture_file_2=null")
    cfg.from_dict(cast(dict, OmegaConf.to_container(hydra_overrides_to_config(overrides))))
    with CleanupStack() as cleanup:
        log = CylinderLog(cfg)
        cleanup.callback(log.close)
        visuals = []
        create_mesh_visual = agxRender.createMeshVisual

        def capture_visual(*args):
            visual = create_mesh_visual(*args)
            visuals.append(visual)
            return visual

        monkeypatch.setattr(agxRender, "createMeshVisual", capture_visual)
        numpy_state = pickle.dumps(np.random.get_state())
        python_state = random.getstate()
        appearances = []
        cfg.visible = True
        for _ in range(2):
            log._create_visual()
            ends = []
            for visual, expected_texture in zip(
                visuals[-2:], (cfg.cut_end_texture_file_1, cfg.cut_end_texture_file_2), strict=True
            ):
                texture = agxRender.getBaseColorTexturePath(visual)
                color = tuple(agxRender.getBaseColor(visual))
                rotation = agxRender.getTextureRotation(visual)
                if expected_texture is not None:
                    assert texture == str(expected_texture)
                    assert color == pytest.approx((1, 1, 1, 1))
                    assert any(rotation == pytest.approx(angle) for angle in (0, np.pi / 2, np.pi, 3 * np.pi / 2))
                else:
                    assert not texture
                    assert color == pytest.approx((1, 0.88, 0.70, 1))
                ends.append((texture, color, rotation))
            appearances.append(ends)
        assert appearances[0] == appearances[1]
        assert pickle.dumps(np.random.get_state()) == numpy_state
        assert random.getstate() == python_state


@configclass
class SegmentedLogOverrideSceneCfg(ConfigBase):
    log_pile: LogPileCfg = LogPileCfg(wood_log_cfg=CylinderLogCfg(), num_logs=1)


@configclass
class SegmentedLogOverrideEnvCfg(ConfigBase):
    scene: SegmentedLogOverrideSceneCfg = SegmentedLogOverrideSceneCfg()


@pytest.fixture(params=[HexagonalLog, OctagonalLog], ids=["hexagonal", "octagonal"])
def log_type(request):
    return request.param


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


def _mesh_edge_counts(meshes):
    """Count shared edges after welding coincident UV seams and flat-normal vertices."""
    edges = Counter()
    for mesh in meshes:
        vertices = [tuple(round(value, 10) for value in vertex) for vertex in mesh.vertices]
        for indices in np.asarray(mesh.indices).reshape(-1, 3):
            a, b, c = (vertices[int(index)] for index in indices)
            # Ignore degenerate triangles when checking surface boundaries.
            if len({a, b, c}) < 3:
                continue
            for start, end in ((a, b), (b, c), (c, a)):
                edges[tuple(sorted((start, end)))] += 1
    return edges


@pytest.mark.parametrize("cap_start", [False, True])
@pytest.mark.parametrize("cap_end", [False, True])
def test_native_bark_mesh_preserves_uvs_and_only_caps_requested_ends(application, cap_start, cap_end):
    mesh = _build_visual_mesh(2.0, 0.6, cap_start=cap_start, cap_end=cap_end)
    vertices = np.array([tuple(vertex) for vertex in mesh.vertices])
    normals = np.array([tuple(normal) for normal in mesh.normals])
    uvs = np.array([tuple(uv) for uv in mesh.texCoords])
    triangles = np.asarray(mesh.indices).reshape(-1, 3)
    assert len(vertices) == len(normals) == len(uvs)
    assert np.all((uvs >= 0) & (uvs <= 1))
    side_vertices = normals[:, 1] == 0
    np.testing.assert_allclose(uvs[side_vertices, 1], vertices[side_vertices, 1] / 2 + 0.5)
    face_normals = np.cross(
        vertices[triangles[:, 1]] - vertices[triangles[:, 0]],
        vertices[triangles[:, 2]] - vertices[triangles[:, 0]],
    )
    assert np.all(np.sum(face_normals * normals[triangles].mean(axis=1), axis=1) > 0)
    for sign, capped in ((-1, cap_start), (1, cap_end)):
        cap_triangles = np.all(vertices[triangles, 1] == sign, axis=1)
        assert bool(cap_triangles.any()) == capped
        if capped:
            np.testing.assert_allclose(normals[triangles[cap_triangles], 1], sign)
            area = np.linalg.norm(face_normals[cap_triangles], axis=1).sum() / 2
            assert area == pytest.approx(32 / 2 * 0.3**2 * np.sin(2 * np.pi / 32))
    edges = _mesh_edge_counts([mesh])
    assert all(count in (1, 2) for count in edges.values())
    assert sum(count == 1 for count in edges.values()) == 32 * (2 - cap_start - cap_end)


@pytest.mark.parametrize("sign", [-1, 1])
def test_cut_end_is_a_single_flat_cap_with_planar_uvs(application, sign):
    mesh = _build_visual_mesh(2.0, 0.6, cap_start=sign < 0, cap_end=sign > 0, include_side=False)
    assert 0 < len(mesh.indices) // 3 <= 32
    assert len(mesh.vertices) == len(mesh.normals) == len(mesh.texCoords)
    assert not len(mesh.colors)
    assert all(vertex.y() == sign for vertex in mesh.vertices)
    assert all(tuple(normal) == (0, sign, 0) for normal in mesh.normals)
    uvs = np.array([tuple(uv) for uv in mesh.texCoords])
    assert np.all((uvs >= 0) & (uvs <= 1))
    for offset in range(0, len(mesh.indices), 3):
        a, b, c = (mesh.vertices[mesh.indices[offset + index]] for index in range(3))
        assert ((b - a) ^ (c - a)).y() * sign > 0


@pytest.mark.parametrize(
    ("num_segments", "taper_ratio", "bend"),
    [(1, 1.0, 0.0), (3, 1.0, 0.0), (3, 0.8, 0.0), (3, 1.0, 0.2), (3, 0.8, 0.2)],
    ids=["single", "straight", "tapered", "bent", "tapered-and-bent"],
)
def test_log_visual_segments_have_closed_surfaces(application, monkeypatch, num_segments, taper_ratio, bend):
    cfg = CylinderLogCfg(
        visible=False,
        length=4.0,
        diameter=0.6,
        segmented_geometry=SegmentedGeometryCfg(
            num_segments=num_segments,
            taper_ratio=taper_ratio,
            segment_bends=tuple((bend, -bend / 2) for _ in range(num_segments)),
        ),
    )
    with CleanupStack() as cleanup:
        log = CylinderLog(cfg)
        cleanup.callback(log.close)
        meshes_by_segment = {}
        create_mesh_visual = agxRender.createMeshVisual

        def capture_visual(mesh, frame, transform):
            meshes_by_segment.setdefault(tuple(transform.getTranslate()), []).append(mesh)
            return create_mesh_visual(mesh, frame, transform)

        monkeypatch.setattr(agxRender, "createMeshVisual", capture_visual)
        cfg.visible = True
        log._create_visual()
        assert len(meshes_by_segment) == num_segments
        assert sum(len(meshes) for meshes in meshes_by_segment.values()) == num_segments + 2
        for meshes in meshes_by_segment.values():
            edges = _mesh_edge_counts(meshes)
            assert edges
            assert all(count == 2 for count in edges.values())
            bark_y = np.array([vertex.y() for vertex in meshes[0].vertices])
            bark_triangles = np.asarray(meshes[0].indices).reshape(-1, 3)
            for cut_end in meshes[1:]:
                assert not np.any(
                    np.all(np.isclose(bark_y[bark_triangles], cut_end.vertices[0].y(), rtol=0, atol=1e-12), axis=1)
                )


def test_cylinder_visuals_follow_segmented_collision_geometry(application, monkeypatch):
    cfg = MultiSquareLogCfg(
        visible=False,
        length=4.0,
        diameter=0.6,
        segmented_geometry=SegmentedGeometryCfg(
            num_segments=2, taper_ratio=0.8, segment_bends=((0.1, 0.0), (0.0, 0.2))
        ),
    )
    with CleanupStack() as cleanup:
        log = MultiSquareLog(cfg)
        cleanup.callback(log.close)
        shapes = _shapes(log)
        calls = []
        create_mesh_visual = agxRender.createMeshVisual

        def capture_visual(mesh, frame, transform):
            calls.append((mesh, frame, transform))
            return create_mesh_visual(mesh, frame, transform)

        monkeypatch.setattr(agxRender, "createMeshVisual", capture_visual)
        cfg.visible = True
        log._create_visual()
        assert len(calls) == 4  # Two bark segments and only the two exposed cut ends.
        for index, (mesh, frame, transform) in enumerate(calls[::2]):
            collision = shapes[index * cfg.num_boxes].getLocalTransform()
            assert tuple(transform.getTranslate()) == pytest.approx(tuple(collision.getTranslate()))
            assert tuple(transform.getRotate() * agx.Vec3.Y_AXIS()) == pytest.approx(
                tuple(collision.getRotate() * agx.Vec3.Y_AXIS())
            )
            assert frame == log.body.getFrame()
            assert min(vertex.y() for vertex in mesh.vertices) == pytest.approx(-1.0)
            assert max(vertex.y() for vertex in mesh.vertices) == pytest.approx(1.0)
            assert max(np.hypot(vertex.x(), vertex.z()) for vertex in mesh.vertices) == pytest.approx(
                log._visual_segments[index][3] / 2
            )
        for sign, (mesh, frame, _) in zip((-1, 1), calls[1::2]):
            assert frame == log.body.getFrame()
            assert all(normal.y() == sign for normal in mesh.normals)
            assert all(vertex.y() == sign for vertex in mesh.vertices)


@pytest.mark.parametrize(("texture_file", "cm_frame_visual"), [(None, False), (Path("custom.jpg"), True)])
def test_log_collision_visual_uses_body_and_configured_appearance(
    application, monkeypatch, texture_file, cm_frame_visual
):
    cfg = MultiSquareLogCfg(
        visible=False,
        use_mesh_visual=False,
        texture_file=texture_file,
        texture_scale=(2.0, 3.0),
        color=(0.2, 0.3, 0.4),
        cm_frame_visual=cm_frame_visual,
    )
    with CleanupStack() as cleanup:
        log = MultiSquareLog(cfg)
        cleanup.callback(log.close)
        bodies, colors, textures, scales, axes = [], [], [], [], []
        monkeypatch.setattr(agxRender, "createVisual", lambda body: bodies.append(body))
        monkeypatch.setattr(agxRender, "createMeshVisual", lambda *args: pytest.fail("Unexpected log mesh visual"))
        monkeypatch.setattr(agxRender, "setBaseColor", lambda visual, color: colors.append(tuple(color)))
        monkeypatch.setattr(agxRender, "setBaseColorTexturePath", lambda visual, path: textures.append(path))
        monkeypatch.setattr(agxRender, "setTextureScale", lambda visual, u, v: scales.append((u, v)))
        monkeypatch.setattr(agxRender, "createAxes", lambda *args: axes.append(args))

        cfg.visible = True
        log._create_visual()

        assert bodies == [log.body]
        assert colors[0] == pytest.approx((1, 1, 1, 1) if texture_file else (*cfg.color, 1))
        assert textures == ([str(texture_file)] if texture_file else [])
        assert scales == ([cfg.texture_scale] if texture_file else [])
        assert len(axes) == int(cm_frame_visual)
        if cm_frame_visual:
            assert axes[0][0] == log.body.getFrame()


@pytest.mark.parametrize("use_mesh_visual", [False, True])
def test_invisible_log_skips_all_visuals(application, monkeypatch, use_mesh_visual):
    def unexpected_visual(*args):
        pytest.fail("Invisible logs must not create visuals or axes")

    monkeypatch.setattr(agxRender, "createVisual", unexpected_visual)
    monkeypatch.setattr(agxRender, "createMeshVisual", unexpected_visual)
    monkeypatch.setattr(agxRender, "createAxes", unexpected_visual)
    with CleanupStack() as cleanup:
        log = MultiSquareLog(MultiSquareLogCfg(visible=False, use_mesh_visual=use_mesh_visual, cm_frame_visual=True))
        cleanup.callback(log.close)
        log._create_visual()


@pytest.mark.parametrize("num_segments", [1, 8])
def test_disabled_rendering_skips_log_pile_visual_construction(sim_ctx, monkeypatch, num_segments):
    from agxcave.agxenvs.assets.wood_logs import wood_log

    def unexpected_visual(*args, **kwargs):
        pytest.fail("Rendering-disabled piles must not build meshes, visuals, or axes")

    monkeypatch.setattr(wood_log, "_build_visual_mesh", unexpected_visual)
    monkeypatch.setattr(agxRender, "createVisual", unexpected_visual)
    monkeypatch.setattr(agxRender, "createMeshVisual", unexpected_visual)
    monkeypatch.setattr(agxRender, "createAxes", unexpected_visual)
    assert sim_ctx.render_interval == 0
    cfg = CylinderLogCfg(
        use_mesh_visual=True,
        cm_frame_visual=True,
        segmented_geometry=SegmentedGeometryCfg(num_segments=num_segments),
    )
    with CleanupStack() as cleanup:
        pile = LogPile(LogPileCfg(wood_log_cfg=cfg, num_logs=1))
        cleanup.callback(pile.close)
        (log,) = pile.logs
        assert len(_shapes(log)) == num_segments
        assert not agxRender.findVisual(log.body.getGeometries()[0]).isValid()
        sim_ctx.step()
        assert sim_ctx.sim.getTimeStamp() == pytest.approx(sim_ctx.dt)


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

    with CleanupStack() as cleanup:
        first = LogPile(cfg)
        cleanup.callback(first.close)
        assert pickle.dumps(np.random.get_state()) == numpy_state
        assert random.getstate() == python_state

        second = LogPile(cfg)
        cleanup.callback(second.close)
        assert random.getstate() == python_state
        assert pickle.dumps(np.random.get_state()) == numpy_state
        for first_log, second_log in zip(first, second):
            assert first_log.get_properties() == second_log.get_properties()
            np.testing.assert_allclose(_geometry_snapshot(first_log), _geometry_snapshot(second_log), atol=1e-12)

        different = LogPile(cfg.replace(seed=1235))
        cleanup.callback(different.close)
        assert any(
            not np.allclose(_geometry_snapshot(first_log), _geometry_snapshot(other_log))
            for first_log, other_log in zip(first, different)
        )


def test_log_type_registration(log_type):
    name, type_id = ("hexagonal", 6) if log_type is HexagonalLog else ("octagonal", 7)
    assert LOGS[name] is log_type
    assert LOG_TYPES[log_type] == type_id
    assert LOG_TYPES_INV[type_id] is log_type
    assert len(set(LOG_TYPES.values())) == len(LOG_TYPES)


def test_save_load_preserves_mixed_pile_after_shuffle(application, tmp_path, monkeypatch):
    # Force a nonidentity shuffle so positional zips cannot silently pass.
    monkeypatch.setattr(random.Random, "shuffle", lambda self, logs: logs.reverse())
    hex_cfg = HexagonalLogCfg(length=2.0, segmented_geometry=SegmentedGeometryCfg(num_segments=2, taper_ratio=0.9))
    oct_cfg = OctagonalLogCfg(length=3.0, segmented_geometry=SegmentedGeometryCfg(num_segments=3, taper_ratio=0.8))
    with CleanupStack() as cleanup:
        pile = LogPile(LogPileCfg(rigid_bodies={"hex": hex_cfg, "oct": oct_cfg}))
        cleanup.callback(pile.close)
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
        cleanup.callback(restored.close)
        assert len(restored) == 2
        for original, loaded in zip(
            sorted(pile, key=lambda log: log.length), sorted(restored, key=lambda log: log.length)
        ):
            assert type(loaded) is type(original)
            assert agx.equivalent(loaded.body.getTransform(), original.body.getTransform(), 1e-12)
            np.testing.assert_allclose(_geometry_snapshot(loaded), _geometry_snapshot(original), atol=1e-12)


@pytest.mark.parametrize(
    "disabled_maps",
    [
        (),
        ("texture_file",),
        ("normal_texture_file", "cut_end_texture_file_2"),
        (
            "texture_file",
            "normal_texture_file",
            "surface_texture_file",
            "cut_end_texture_file_1",
            "cut_end_texture_file_2",
        ),
    ],
)
def test_pile_round_trip_preserves_texture_settings(sim_ctx, tmp_path, monkeypatch, disabled_maps):
    # Visual handles can be tested without initializing a GPU viewer session.
    monkeypatch.setattr(sim_ctx, "_render_interval", 1)
    cfg = CylinderLogCfg(color=(0.0, 0.0, 1.0), texture_scale=(2.0, 3.0))
    # Use a nondefault path so restoring defaults cannot pass as a round trip.
    custom_bark = tmp_path / "custom-bark.jpg"
    custom_bark.write_bytes(cast(Path, cfg.texture_file).read_bytes())
    cfg.texture_file = custom_bark
    cfg.from_dict(dict.fromkeys(disabled_maps))
    with CleanupStack() as cleanup:
        pile = LogPile(LogPileCfg(rigid_bodies={"blue": cfg}))
        cleanup.callback(pile.close)
        path = tmp_path / "appearance.bin"
        visuals = []
        create_mesh_visual = agxRender.createMeshVisual

        def capture_visual(*args):
            visual = create_mesh_visual(*args)
            visuals.append(visual)
            return visual

        pile.save(path)
        record = json.loads(path.read_bytes()[12:])["logs"][0]
        configured_paths = cfg.to_dict()
        for field in LOG_TEXTURE_FIELDS:
            texture = configured_paths[field]
            if texture is None:
                expected = None
            elif field == "texture_file":
                expected = str(custom_bark)
            else:
                expected = "agxcave://agxenvs/assets/wood_logs/textures/" + texture.name
            assert record[field] == expected
            assert record["config"][field] == expected
        monkeypatch.setattr(agxRender, "createMeshVisual", capture_visual)
        restored = LogPile.from_file(path)
        cleanup.callback(restored.close)
        loaded_cfg = restored.logs[0].cfg
        assert loaded_cfg.texture_file == cfg.texture_file
        assert loaded_cfg.normal_texture_file == cfg.normal_texture_file
        assert loaded_cfg.surface_texture_file == cfg.surface_texture_file
        assert loaded_cfg.cut_end_texture_file_1 == cfg.cut_end_texture_file_1
        assert loaded_cfg.cut_end_texture_file_2 == cfg.cut_end_texture_file_2
        assert loaded_cfg.texture_scale == cfg.texture_scale
        assert loaded_cfg.color == cfg.color
        assert agxRender.getBaseColorTexturePath(visuals[0]) == (str(cfg.texture_file) if cfg.texture_file else "")
        assert tuple(agxRender.getBaseColor(visuals[0])) == pytest.approx(
            (1, 1, 1, 1) if cfg.texture_file else (*cfg.color, 1)
        )


@pytest.mark.parametrize("use_mesh_visual", [False, True])
def test_log_round_trip_preserves_visual_mode(sim_ctx, tmp_path, monkeypatch, use_mesh_visual):
    monkeypatch.setattr(sim_ctx, "_render_interval", 1)
    cfg = SquareLogCfg(texture_file=None, use_mesh_visual=use_mesh_visual)
    with CleanupStack() as cleanup:
        pile = LogPile(LogPileCfg(rigid_bodies={"square": cfg}))
        cleanup.callback(pile.close)
        body_visuals, mesh_visuals = [], []
        create_visual = agxRender.createVisual
        create_mesh_visual = agxRender.createMeshVisual

        def capture_body_visual(body):
            body_visuals.append(body)
            return create_visual(body)

        def capture_mesh_visual(*args):
            visual = create_mesh_visual(*args)
            mesh_visuals.append(visual)
            return visual

        path = tmp_path / "visual-mode.bin"
        pile.save(path)
        monkeypatch.setattr(agxRender, "createVisual", capture_body_visual)
        monkeypatch.setattr(agxRender, "createMeshVisual", capture_mesh_visual)
        restored = LogPile.from_file(path)
        cleanup.callback(restored.close)
        loaded = restored.logs[0]
        assert isinstance(loaded, SquareLog)
        assert loaded.cfg.use_mesh_visual is use_mesh_visual
        if use_mesh_visual:
            assert not body_visuals
            assert len(mesh_visuals) == 3
        else:
            assert body_visuals == [loaded.body]
            assert not mesh_visuals
            visual = agxRender.findVisual(loaded.body.getGeometries()[0])
            assert tuple(agxRender.getBaseColor(visual)) == pytest.approx((*cfg.color, 1))


@pytest.mark.parametrize("restore_method", ["properties", "pile_copy", "pile_file"])
@pytest.mark.parametrize("density", [None, 650])
def test_log_round_trip_preserves_full_config(sim_ctx, tmp_path, restore_method, density):
    cfg = MultiSkewLogCfg(
        name="saved-log",
        diameter=0.6,
        length=2.0,
        num_boxes=1,
        skew=1.25,
        material_name="SavedLogMaterial",
        density=density,
        enable_collisions=False,
        motion_control="kinematics",
        visible=False,
        cm_frame_visual=True,
        color=(0.2, 0.3, 0.4),
        texture_file=tmp_path / "bark.jpg",
        normal_texture_file=None,
        surface_texture_file=tmp_path / "surface.jpg",
        cut_end_texture_file_1=None,
        cut_end_texture_file_2=tmp_path / "end.png",
        texture_scale=(2.0, 3.0),
        texture_repeat=False,
        use_mesh_visual=False,
        relaxation=RelaxationCfg(
            enabled=True,
            required=False,
            bodies=(RelaxedBodyCfg(body="saved-log", max_linear_velocity=0.2, max_angular_velocity=0.3),),
        ),
        init_state=RigidBodyCfg.InitialStateCfg(
            pos=(1.0, 2.0, 3.0),
            lin_vel=(0.1, 0.2, 0.3),
            ang_vel=(0.4, 0.5, 0.6),
        ),
        pose=((0.0, 0.0, 0.0, 1.0), (10.0, 20.0, 30.0)),
        segmented_geometry=SegmentedGeometryCfg(
            num_segments=2,
            bend_angle_sigma=0.1,
            taper_ratio=0.9,
            segment_bends=((0.1, 0.2), (0.3, 0.4)),
        ),
    )
    with CleanupStack() as cleanup:
        source = cfg.class_type(cfg)
        cleanup.callback(source.close)
        transform = agx.AffineMatrix4x4(agx.Quat(0.4, agx.Vec3.Z_AXIS()), agx.Vec3(4, 5, 6))
        source.set_pose(transform)
        # Current velocities are not the saved initialization contract.
        source.body.setVelocity(agx.Vec3(7, 8, 9))
        properties = json.loads(json.dumps(source.get_properties()))
        before = copy.deepcopy(properties)

        generated_cfg = WoodLogCfg.from_properties(properties, restore_pose=False)
        expected_generated = cfg.replace(pose=None)
        assert generated_cfg.to_dict() == expected_generated.to_dict()

        if restore_method == "properties":
            loaded = Log.from_properties(properties)
            cleanup.callback(loaded.close)
        else:
            if restore_method == "pile_copy":
                restored = LogPile.from_list([source])
                cleanup.callback(restored.close)
            else:
                payload = {
                    "header": {
                        "pile_type_int": 2,
                        "terrain_type_int": 0,
                        "num_logs": 1,
                        "grip_position": [0, 0, 0],
                        "grip_direction": [0, 0, 0],
                    },
                    "logs": [properties],
                }
                path = tmp_path / "full-config.bin"
                path.write_bytes(b"AGXCPILE" + struct.pack("<I", 2) + json.dumps(payload).encode())
                restored = LogPile.from_file(path)
                cleanup.callback(restored.close)
                restored.save(tmp_path / "resaved.bin")
                _, records = load_pile_info(tmp_path / "resaved.bin")
                assert records[0][1].to_dict() == restored.logs[0].cfg.to_dict()
            loaded = restored.logs[0]

        expected = cfg.copy()
        expected.init_state.pos = cast(tuple[float, float, float], tuple(transform.getTranslate()))
        expected.init_state.rot = cast(tuple[float, float, float, float], tuple(transform.getRotate()))
        expected.pose = (expected.init_state.rot, expected.init_state.pos)
        assert loaded.cfg.to_dict() == expected.to_dict()
        assert loaded.body.getName() == "saved-log"
        assert loaded.body.getMotionControl() == agx.RigidBody.KINEMATICS
        assert all(not geometry.getEnableCollisions() for geometry in loaded.body.getGeometries())
        if density is not None:
            assert loaded.get_material(cfg.material_name).getBulkMaterial().getDensity() == pytest.approx(density)
        assert agx.equivalent(loaded.body.getTransform(), transform, 1e-12)
        np.testing.assert_allclose(_geometry_snapshot(loaded), _geometry_snapshot(source), atol=1e-12)
        assert properties == before
        loaded.cfg.relaxation.bodies[0].max_linear_velocity = 0.9
        assert properties == before
        assert source.cfg.relaxation.bodies[0].max_linear_velocity == 0.2


def test_saved_config_cannot_override_registered_log_type():
    properties = {
        "log_type_int": LOG_TYPES[CylinderLog],
        "config": {"class_type": "os:system"},
    }
    with pytest.raises(ValueError, match="class_type does not match"):
        WoodLogCfg.from_properties(properties)


def test_older_versioned_pile_uses_default_textures(application, tmp_path):
    record = {
        "log_type_int": LOG_TYPES[CylinderLog],
        "diameter": 0.4,
        "length": 2.0,
        "color": [0.0, 0.0, 1.0],
        "transform": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
        "segmented_geometry": {
            "num_segments": 1,
            "bend_angle_sigma": 0.0,
            "taper_ratio": 1.0,
            "segment_bends": None,
        },
    }
    payload = {
        "header": {
            "pile_type_int": 0,
            "terrain_type_int": 0,
            "num_logs": 1,
            "grip_position": [0, 0, 0],
            "grip_direction": [0, 0, 0],
        },
        "logs": [record],
    }
    path = tmp_path / "older-versioned.bin"
    path.write_bytes(b"AGXCPILE" + struct.pack("<I", 2) + json.dumps(payload).encode())
    with CleanupStack() as cleanup:
        restored = LogPile.from_file(path)
        cleanup.callback(restored.close)
        cfg = restored.logs[0].cfg
        defaults = CylinderLogCfg()
        assert cfg.color == (0.0, 0.0, 1.0)
        assert cfg.texture_file == defaults.texture_file
        assert cfg.normal_texture_file == defaults.normal_texture_file
        assert cfg.surface_texture_file == defaults.surface_texture_file
        assert cfg.cut_end_texture_file_1 == defaults.cut_end_texture_file_1
        assert cfg.cut_end_texture_file_2 == defaults.cut_end_texture_file_2
        assert cfg.texture_scale == defaults.texture_scale
        assert cfg.use_mesh_visual is defaults.use_mesh_visual
        assert cfg.density == defaults.density
        assert cfg.enable_collisions is defaults.enable_collisions
        assert cfg.motion_control == defaults.motion_control
        assert cfg.relaxation.to_dict() == defaults.relaxation.to_dict()
        assert cfg.init_state.lin_vel == defaults.init_state.lin_vel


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

    with CleanupStack() as cleanup:
        loaded_pile = LogPile.from_file(path)
        cleanup.callback(loaded_pile.close)
        loaded = loaded_pile.logs[0]
        assert type(loaded) is legacy_log_type
        assert loaded.length == 2.0
        assert loaded.diameter == 0.25
        assert tuple(loaded.body.getPosition()) == pytest.approx((1.0, 2.0, 3.0))
        assert loaded.cfg.segmented_geometry.num_segments == 1
        defaults = SquareLogCfg()
        assert loaded.cfg.texture_file == defaults.texture_file
        assert loaded.cfg.normal_texture_file == defaults.normal_texture_file
        assert loaded.cfg.surface_texture_file == defaults.surface_texture_file
        assert loaded.cfg.cut_end_texture_file_1 == defaults.cut_end_texture_file_1
        assert loaded.cfg.cut_end_texture_file_2 == defaults.cut_end_texture_file_2
        # Legacy input can be migrated simply by saving the loaded pile.
        migrated = tmp_path / "migrated.bin"
        migrated_pile = LogPile.from_list([loaded])
        cleanup.callback(migrated_pile.close)
        migrated_pile.save(migrated)
        assert migrated.read_bytes().startswith(b"AGXCPILE")
        restored_pile = LogPile.from_file(migrated)
        cleanup.callback(restored_pile.close)
        assert type(restored_pile.logs[0]) is legacy_log_type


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


def test_from_properties_restores_mesh_source_and_geometry(sim_ctx, tmp_path, monkeypatch):
    monkeypatch.setattr(sim_ctx, "_render_interval", 1)
    visual_bodies = []
    create_visual = agxRender.createVisual

    def capture_visual(body):
        visual_bodies.append(body)
        return create_visual(body)

    monkeypatch.setattr(agxRender, "createVisual", capture_visual)
    monkeypatch.setattr(agxRender, "createMeshVisual", lambda *args: pytest.fail("Unexpected procedural log visual"))
    mesh_file = tmp_path / "tetrahedron.obj"
    mesh_file.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n")
    with CleanupStack() as cleanup:
        original = MeshLog(MeshLogCfg(mesh_file=str(mesh_file), diameter=0.4, length=2.0))
        cleanup.callback(original.close)
        properties = original.get_properties()
        restored = Log.from_properties(properties)
        cleanup.callback(restored.close)
        assert visual_bodies == [original.body, restored.body]
        assert type(restored) is MeshLog
        assert type(restored.cfg) is MeshLogCfg
        expected = copy.deepcopy(properties)
        assert restored.cfg.pose is not None
        expected["config"]["pose"] = [list(part) for part in restored.cfg.pose]
        assert restored.get_properties() == expected
        original_mesh = cast(agxCollide.Trimesh, _shapes(original)[0].asTrimesh())
        restored_mesh = cast(agxCollide.Trimesh, _shapes(restored)[0].asTrimesh())
        vertices = np.array([tuple(original_mesh.getVertex(index)) for index in range(original_mesh.getNumVertices())])
        assert np.ptp(vertices, axis=0) == pytest.approx((0.4, 2.0, 0.4))
        assert [tuple(point) for point in original.get_endpoints()] == pytest.approx([(0, 1, 0), (0, -1, 0)])
        assert restored_mesh.getNumVertices() == original_mesh.getNumVertices()
        np.testing.assert_allclose(
            [tuple(restored_mesh.getVertex(index)) for index in range(restored_mesh.getNumVertices())],
            [tuple(original_mesh.getVertex(index)) for index in range(original_mesh.getNumVertices())],
        )


def test_explicit_mapping_keys_identify_assets_independently_of_body_names(application, monkeypatch):
    monkeypatch.setattr(random.Random, "shuffle", lambda self, logs: logs.reverse())
    cfg = LogPileCfg(
        num_logs=3,
        rigid_bodies={
            "z_first": HexagonalLogCfg(name="hex", length=2.0, segmented_geometry=SegmentedGeometryCfg(num_segments=2)),
            "a_second": OctagonalLogCfg(length=3.0, segmented_geometry=SegmentedGeometryCfg(num_segments=3)),
        },
    )
    with CleanupStack() as cleanup:
        pile = LogPile(cfg)
        cleanup.callback(pile.close)
        assert cfg.num_logs == 3
        assert len(pile) == 2
        assert list(pile.assets) == ["z_first", "a_second"]
        assert list(pile.bodies) == ["z_first", "a_second"]
        assert pile.logs == list(pile.assets.values())
        assert [type(log) for log in pile] == [HexagonalLog, OctagonalLog]
        assert [len(_shapes(log)) for log in pile] == [6, 12]
        assert all(
            cast(agx.Material, log.body.getGeometries()[0].getMaterial()).getName() == "LogMaterial" for log in pile
        )
        assert [log.length for log in pile] == [2.0, 3.0]
        expected_names = ["hex", "a_second"]
        assert [log.body.getName() for log in pile] == expected_names
        for key, asset in pile.assets.items():
            assert pile.bodies[key] is asset.body
        pile.reset()
        assert [log.body.getName() for log in pile] == expected_names


def test_pile_preserves_and_restores_distinct_materials(application, tmp_path):
    with CleanupStack() as cleanup:
        pile = LogPile(
            LogPileCfg(
                rigid_bodies={
                    "pine": CylinderLogCfg(material_name="Pine"),
                    "oak": SquareLogCfg(material_name="Oak"),
                    "pine2": CylinderLogCfg(material_name="Pine"),
                }
            )
        )
        cleanup.callback(pile.close)

        def check_materials(candidate):
            for log in candidate:
                material = candidate.get_material(log.cfg.material_name)
                assert log.body.getGeometries()[0].getMaterial() == material
            with pytest.raises(KeyError):
                candidate.get_material("Unknown")

        check_materials(pile)
        path = tmp_path / "materials.bin"
        pile.save(path)
        restored = LogPile.from_file(path)
        cleanup.callback(restored.close)
        assert [log.cfg.material_name for log in restored] == ["Pine", "Oak", "Pine"]
        check_materials(restored)


def test_explicit_pile_construction_preserves_caller_config_for_reuse(application):
    cfg = LogPileCfg(
        rigid_bodies={
            "named": HexagonalLogCfg(length=2.0, segmented_geometry=SegmentedGeometryCfg(num_segments=8)),
        }
    )
    original = cfg.to_dict()
    with CleanupStack() as cleanup:
        first = LogPile(cfg)
        cleanup.callback(first.close)
        cfg.validate()
        assert cfg.to_dict() == original
        assert cfg.rigid_bodies["named"].name is None
        assert cast(WoodLogCfg, cfg.rigid_bodies["named"]).segmented_geometry.segment_bends is None
        assert cast(Log, first.assets["named"]).cfg.segmented_geometry.segment_bends is not None

        second_cfg = cfg.copy()
        cast(WoodLogCfg, second_cfg.rigid_bodies["named"]).length = 4.0
        second = LogPile(second_cfg)
        cleanup.callback(second.close)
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
    with CleanupStack() as cleanup:
        expected = LogPile(env_cfg.scene.log_pile)
        cleanup.callback(expected.close)

        saved = yaml.safe_load(yaml.safe_dump(_cfg_to_yaml_data(env_cfg)))
        restored_env = template.copy()
        restored_env.from_dict(cast(dict, _rehydrate_path_values(saved, restored_env)))
        restored_env.validate()
        restored = LogPile(restored_env.scene.log_pile)
        cleanup.callback(restored.close)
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
            assert agx.equivalent(
                restored.assets[key].body.getTransform(), expected.assets[key].body.getTransform(), 1e-12
            )


def test_explicit_poses_use_pile_frame_and_preserve_identity_pose(application):
    with CleanupStack() as cleanup:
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
        cleanup.callback(pile.close)
        first, identity = pile.logs
        assert tuple(first.body.getPosition()) == pytest.approx((8.0, 21.0, 33.0))
        rotation = first.body.getRotation()
        assert tuple(rotation * agx.Vec3.X_AXIS()) == pytest.approx((0.0, 1.0, 0.0))
        assert tuple(rotation * agx.Vec3.Y_AXIS()) == pytest.approx((0.0, 0.0, 1.0))
        assert tuple(identity.body.getPosition()) == pytest.approx((10.0, 20.0, 30.0))
        assert tuple(identity.body.getRotation() * agx.Vec3.X_AXIS()) == pytest.approx((0.0, 1.0, 0.0))


def test_reset_reapplies_fixed_poses_and_resamples_only_generated_logs(application):
    cfg = LogPileCfg(
        position=(0.0, 0.0, 0.0),
        yaw=0.0,
        sigma_pos=1.0,
        sigma_rot=0.5,
        seed=1234,
        rigid_bodies={
            "Log_00000": HexagonalLogCfg(
                pose=((0.0, 0.0, 0.0, 1.0), (1.0, 2.0, 10.0)),
                segmented_geometry=SegmentedGeometryCfg(num_segments=8),
            ),
            "Log_00001": OctagonalLogCfg(diameter=0.4, segmented_geometry=SegmentedGeometryCfg(num_segments=8)),
        },
    )
    with CleanupStack() as cleanup:
        pile = LogPile(cfg)
        cleanup.callback(pile.close)
        reference = LogPile(cfg)
        cleanup.callback(reference.close)
        fixed, generated = pile.logs
        for log in pile:
            log.body.setPosition(agx.Vec3(100, 100, 100))
            log.body.setVelocity(agx.Vec3(1, 2, 3))
            log.body.setAngularVelocity(agx.Vec3(3, 2, 1))

        generated_positions = []
        for _ in range(2):
            pile.reset()
            reference.reset()
            assert tuple(fixed.body.getPosition()) == pytest.approx((1.0, 2.0, 10.0))
            position = tuple(generated.body.getPosition())
            generated_positions.append(position)
            assert position == pytest.approx(tuple(reference.logs[1].body.getPosition()))
            assert position[2] == pytest.approx(0.2)
            assert tuple(fixed.body.getRotation() * agx.Vec3.X_AXIS()) == pytest.approx((1.0, 0.0, 0.0))
            for log in pile:
                assert log.body.getVelocity().length() == 0.0
                assert log.body.getAngularVelocity().length() == 0.0
        assert generated_positions[0] != pytest.approx(generated_positions[1])
        assert pile.logs == [fixed, generated]


def test_fixed_poses_follow_pile_translation_and_rotation_on_reset(application):
    with CleanupStack() as cleanup:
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
        cleanup.callback(pile.close)
        pile.translate((2.0, 3.0, 1.0))
        pile.rotate(math.pi / 2)
        log = pile.logs[0]
        before = log.body.getTransform()
        assert tuple(log.body.getPosition()) == pytest.approx((3.0, 6.0, 1.0))
        pile.reset()
        assert agx.equivalent(log.body.getTransform(), before, 1e-12)


def test_template_pile_construction_preserves_caller_config_for_reuse(application):
    cfg = LogPileCfg(wood_log_cfg=CylinderLogCfg(length=2.0, diameter=0.4), num_logs=2)
    with CleanupStack() as cleanup:
        first = LogPile(cfg)
        cleanup.callback(first.close)
        first.cfg.validate()
        assert first.cfg.rigid_bodies == {}
        assert cfg.rigid_bodies == {}

        second_cfg = cfg.replace(num_logs=5)
        assert second_cfg.wood_log_cfg is not None
        second_cfg.wood_log_cfg.length = 3.0
        second_cfg.wood_log_cfg.diameter = 0.6
        second = LogPile(second_cfg)
        cleanup.callback(second.close)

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
    with CleanupStack() as cleanup:
        original = OctagonalLog(OctagonalLogCfg(segmented_geometry=SegmentedGeometryCfg(num_segments=8)))
        cleanup.callback(original.close)
        original.set_pose(world_pose)
        properties = original.get_properties()
        cfg = WoodLogCfg.from_properties(properties, pile_frame=(frame_rotation, frame_position)).replace(
            name="restored"
        )

        standalone_cfg = WoodLogCfg.from_properties(properties)
        standalone = standalone_cfg.class_type(standalone_cfg)
        cleanup.callback(standalone.close)
        assert agx.equivalent(standalone.body.getTransform(), world_pose, 1e-12)
        np.testing.assert_allclose(_geometry_snapshot(standalone), _geometry_snapshot(original), atol=1e-12)

        assert cfg.pose is not None
        assert tuple(cfg.pose[1]) == pytest.approx((1.0, 2.0, 3.0))
        for axis in (agx.Vec3.X_AXIS(), agx.Vec3.Y_AXIS(), agx.Vec3.Z_AXIS()):
            assert tuple(agx.Quat(*cfg.pose[0]) * axis) == pytest.approx(tuple(local_rotation * axis))
        restored = LogPile(LogPileCfg(rigid_bodies={"Log_00000": cfg}, position=(10.0, 20.0, 30.0), yaw=yaw))
        cleanup.callback(restored.close)
        assert agx.equivalent(restored.logs[0].body.getTransform(), world_pose, 1e-12)
        assert restored.logs[0].body.getName() == "restored"
        assert type(restored.logs[0]) is OctagonalLog
        restored.logs[0].body.setPosition(agx.Vec3(100, 100, 100))
        restored.reset()
        assert agx.equivalent(restored.logs[0].body.getTransform(), world_pose, 1e-12)


def test_log_cfg_from_properties_can_use_generated_placement(application):
    with CleanupStack() as cleanup:
        original = HexagonalLog(HexagonalLogCfg(segmented_geometry=SegmentedGeometryCfg(num_segments=8)))
        cleanup.callback(original.close)
        original.body.setPosition(agx.Vec3(100, 100, 100))
        cfg = WoodLogCfg.from_properties(original.get_properties(), restore_pose=False)
        assert cfg.pose is None
        pile = LogPile(LogPileCfg(rigid_bodies={"Log_00000": cfg}, position=(0.0, 0.0, 0.0), yaw=0.0))
        cleanup.callback(pile.close)
        assert tuple(pile.logs[0].body.getPosition()) == pytest.approx((0.0, 0.0, cfg.diameter / 2))
        np.testing.assert_allclose(_geometry_snapshot(pile.logs[0]), _geometry_snapshot(original), atol=1e-12)


def test_initial_log_properties_refresh_after_reset_and_survive_movement(application):
    with CleanupStack() as cleanup:
        pile = LogPile(
            LogPileCfg(
                wood_log_cfg=HexagonalLogCfg(
                    color=(0.1, 0.2, 0.3), segmented_geometry=SegmentedGeometryCfg(num_segments=8)
                ),
                num_logs=3,
                sigma_pos=1.0,
                sigma_rot=0.5,
                seed=1234,
            )
        )
        cleanup.callback(pile.close)
        initial = [log.get_properties() for log in pile]
        assert pile.initial_log_properties == initial
        edited = pile.initial_log_properties
        edited[0]["color"][0] = 0.9
        edited[0]["transform"][12] = 1000.0
        edited[0]["segmented_geometry"]["segment_bends"] = ((10.0, 10.0),)
        edited.pop()
        assert pile.initial_log_properties == initial
        assert [log.get_properties() for log in pile] == initial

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
        latest = pile.initial_log_properties
        pile.logs[0].cfg.color = (0.8, 0.2, 0.3)
        assert pile.initial_log_properties == latest


def test_initial_randomized_pile_can_be_recreated_from_snapshot(application):
    with CleanupStack() as cleanup:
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
        cleanup.callback(pile.close)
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
                    f"Log_{index:05}": WoodLogCfg.from_properties(properties)
                    for index, properties in enumerate(snapshot)
                },
                position=(0.0, 0.0, 0.0),
                yaw=0.0,
            )
        )
        cleanup.callback(recreated.close)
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


PROCEDURAL_PROFILES = {
    "cylinder": (CylinderLogCfg, (0, 1, 0), 1),
    "square": (SquareLogCfg, (0, 1, 0), 1),
    "multisquare": (MultiSquareLogCfg, (0, 1, 0), 5),
    "multiskew": (MultiSkewLogCfg, (0, 1, 0), 2),
    "hexagonal": (HexagonalLogCfg, (0, 1, 0), 3),
    "octagonal": (OctagonalLogCfg, (0, 1, 0), 4),
    "random_diameter": (RandomDiameterLogCfg, (0, 1, 0), 1),
}


@pytest.fixture
def procedural_profile(request):
    cfg_type, axis, shape_count = PROCEDURAL_PROFILES[request.param]
    cfg = cfg_type(length=4.0, diameter=0.6)
    if isinstance(cfg, MultiSquareLogCfg):
        cfg.num_boxes = 5
    if isinstance(cfg, MultiSkewLogCfg):
        cfg.num_boxes = 2
        cfg.skew = 1.3
    if isinstance(cfg, RandomDiameterLogCfg):
        cfg.sigma = 0.0
    return cfg, np.array(axis, dtype=float), shape_count


@pytest.mark.parametrize("procedural_profile", PROCEDURAL_PROFILES, indirect=True)
def test_procedural_profiles_default_to_straight_geometry(application, procedural_profile):
    cfg, axis, count = procedural_profile
    with CleanupStack() as cleanup:
        log = cfg.class_type(cfg)
        cleanup.callback(log.close)
        assert len(_shapes(log)) == count
        start, end = log.get_endpoints()
        assert tuple(start) == pytest.approx(-axis * 2)
        assert tuple(end) == pytest.approx(axis * 2)
        if isinstance(cfg, (HexagonalLogCfg, OctagonalLogCfg)):
            for index, shape in enumerate(_shapes(log)):
                assert tuple(shape.asBox().getHalfExtents()) == pytest.approx(_half_extents(cfg.class_type, 4.0, 0.6))
                transform = shape.getLocalTransform()
                assert tuple(transform.getTranslate()) == pytest.approx((0.0, 0.0, 0.0))
                rotation = transform.getRotate()
                assert tuple(rotation * agx.Vec3.Y_AXIS()) == pytest.approx((0.0, 1.0, 0.0))
                angle = index * math.pi / count
                assert tuple(rotation * agx.Vec3.X_AXIS()) == pytest.approx((math.cos(angle), 0.0, -math.sin(angle)))


@pytest.mark.parametrize("procedural_profile", ["cylinder"], indirect=True)
def test_single_segment_ignores_bending_and_taper(application, procedural_profile):
    taper_ratio = 0.985
    cfg, _, _ = procedural_profile
    with CleanupStack() as cleanup:
        straight = cfg.class_type(cfg.copy())
        cleanup.callback(straight.close)

        cfg.segmented_geometry = SegmentedGeometryCfg(
            num_segments=1,
            bend_angle_sigma=0.5,
            taper_ratio=taper_ratio,
            segment_bends=((0.3, math.pi / 2),),
        )
        log = cfg.class_type(cfg)
        cleanup.callback(log.close)
        np.testing.assert_allclose(_geometry_snapshot(log), _geometry_snapshot(straight), atol=1e-12)
        np.testing.assert_allclose(
            [tuple(p) for p in log.get_endpoints()], [tuple(p) for p in straight.get_endpoints()], atol=1e-12
        )


@pytest.mark.parametrize("procedural_profile", PROCEDURAL_PROFILES, indirect=True)
def test_all_segmented_profiles_follow_bent_centerline_and_stepped_taper(application, procedural_profile):
    cfg, axis, count = procedural_profile
    cfg.segmented_geometry = SegmentedGeometryCfg(
        num_segments=2, taper_ratio=0.8, segment_bends=((0.0, math.pi / 6), (0.0, -math.pi / 12))
    )

    with CleanupStack() as cleanup:
        log = cfg.class_type(cfg)
        cleanup.callback(log.close)
        assert log.get_properties()["segmented_geometry"]["segment_bends"] == cfg.segmented_geometry.segment_bends
        shapes = _shapes(log)
        assert len(shapes) == count * 2
        endpoint = -axis * 2
        for segment, heading in enumerate((math.pi / 6, math.pi / 12)):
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


@pytest.mark.parametrize(
    ("procedural_profile", "use_segmented_geometry"),
    [
        ("cylinder", True),
        ("multisquare", False),
        ("multiskew", True),
        ("random_diameter", False),
        ("random_diameter", True),
    ],
    indirect=["procedural_profile"],
)
def test_profiles_round_trip_geometry_mode_and_sampled_bends(
    application, procedural_profile, use_segmented_geometry, tmp_path
):
    cfg, _, _ = procedural_profile
    if isinstance(cfg, RandomDiameterLogCfg):
        cfg.sigma = 0.15
    if use_segmented_geometry:
        cfg.segmented_geometry = SegmentedGeometryCfg(num_segments=3, taper_ratio=0.9, bend_angle_sigma=0.1)
    with CleanupStack() as cleanup:
        source = cfg.class_type(cfg)
        cleanup.callback(source.close)
        source.set_pose(agx.AffineMatrix4x4(agx.Quat(0.4, agx.Vec3.X_AXIS()), agx.Vec3(1, 2, 3)))
        properties = json.loads(json.dumps(source.get_properties()))

        decoded = WoodLogCfg.from_properties(properties)
        assert isinstance(decoded, WoodLogCfg)
        assert LOG_CFG_TYPES[type(source)] is type(decoded)
        assert (decoded.segmented_geometry.num_segments > 1) == use_segmented_geometry
        if isinstance(decoded, RandomDiameterLogCfg):
            assert decoded.sigma == 0.0
        direct = Log.from_properties(properties)
        cleanup.callback(direct.close)
        pile = LogPile.from_list([source])
        cleanup.callback(pile.close)
        path = tmp_path / "profile.bin"
        pile.save(path)
        assert struct.unpack("<I", path.read_bytes()[8:12])[0] == 2
        loaded = LogPile.from_file(path)
        cleanup.callback(loaded.close)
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
    with CleanupStack() as cleanup:
        segmented_pile = LogPile(env_cfg.scene.log_pile.copy())
        cleanup.callback(segmented_pile.close)
        assert len(_shapes(segmented_pile.logs[0])) == 2

        # YAML playback updates the existing one-segment config from a straight default.
        saved = yaml.safe_load(yaml.safe_dump(_cfg_to_yaml_data(env_cfg)))
        restored = SegmentedLogOverrideEnvCfg()
        restored.from_dict(cast(dict, _rehydrate_path_values(saved, restored)))
        restored_log_cfg = restored.scene.log_pile.wood_log_cfg
        assert restored_log_cfg is not None
        assert _segmented_geometry(restored_log_cfg).num_segments == 2

        env_cfg.from_dict({"scene": {"log_pile": {"wood_log_cfg": {"segmented_geometry": {"num_segments": 4}}}}})
        log_cfg = env_cfg.scene.log_pile.wood_log_cfg
        assert log_cfg is not None, "The update must retain the log template."
        assert _segmented_geometry(log_cfg).num_segments == 4
        env_cfg.from_dict({"scene": {"log_pile": {"wood_log_cfg": {"segmented_geometry": {"num_segments": 1}}}}})
        log_cfg = env_cfg.scene.log_pile.wood_log_cfg
        assert log_cfg is not None, "The update must retain the log template."
        assert log_cfg.segmented_geometry.num_segments == 1
        assert log_cfg.segmented_geometry.taper_ratio == SegmentedGeometryCfg().taper_ratio
        straight_pile = LogPile(env_cfg.scene.log_pile.copy())
        cleanup.callback(straight_pile.close)
        assert len(_shapes(straight_pile.logs[0])) == 1
        env_cfg.from_dict({"scene": {"log_pile": {"wood_log_cfg": {"segmented_geometry": {"num_segments": 4}}}}})
        updated_pile = LogPile(env_cfg.scene.log_pile.copy())
        cleanup.callback(updated_pile.close)
        assert len(_shapes(updated_pile.logs[0])) == 4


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

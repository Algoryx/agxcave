"""Visual suppression is independent of whether headless AGX maps OSG nodes."""

from pathlib import Path
from types import SimpleNamespace

import agxOSG
import pytest

from agxcave.agxenvs.assets import BoxRigidBodyCfg, OpenPlxRigidBodyCfg
from agxcave.agxenvs.assets import openplx_load as loader_module
from agxcave.agxenvs.assets.openplx_load import OpenPLXLoad
from agxcave.agxenvs.assets.openplx_load_cfg import OpenPLXLoadCfg


@pytest.mark.parametrize("visible", [False, True])
def test_primitive_visibility_controls_visuals_and_cm_axes(sim_ctx, monkeypatch, visible):
    axes = []
    create_axes = agxOSG.createAxes

    def record_axes(*args):
        axes.append(args)
        return create_axes(*args)

    monkeypatch.setattr(agxOSG, "createAxes", record_axes)
    cfg = BoxRigidBodyCfg(cm_frame_visual=True)
    if not visible:
        cfg.visible = False
    asset = cfg.class_type(cfg)
    try:
        geometry = asset.body.getGeometries()[0]
        assert (agxOSG.findGeometryNode(geometry, sim_ctx.root) is not None) == visible
        assert len(axes) == int(visible)
    finally:
        asset.close()


@pytest.mark.parametrize("visible", [False, True])
def test_imported_visibility_controls_loader_mapping_and_cm_axes(sim_ctx, tmp_path, monkeypatch, visible):
    model = tmp_path / "visual_body.openplx"
    model.write_text("""visual_body is Physics3D.System:
    body is Physics3D.Bodies.RigidBody:
        geometry is Physics3D.Geometries.Box:
            size: {0.1, 0.1, 0.1}
        visual is Visuals.Geometries.Box:
            size: {0.1, 0.1, 0.1}
        inertia.mass: 1
""")
    loads = []
    axes = []
    build_options = OpenPLXLoad._build_options
    load_file = sim_ctx.app.loadOpenPlxFile
    create_axes = agxOSG.createAxes

    def mapping_options(self):
        # Start enabled so a missing withMapVisuals(False) cannot pass accidentally.
        return build_options(self).withMapVisuals(True)

    def record_load(path, visual_root, options):
        loads.append((visual_root, options.mapVisuals()))
        return load_file(path, visual_root, options)

    def record_axes(*args):
        axes.append(args)
        return create_axes(*args)

    monkeypatch.setattr(OpenPLXLoad, "_build_options", mapping_options)
    monkeypatch.setattr(loader_module, "application", lambda: SimpleNamespace(loadOpenPlxFile=record_load))
    monkeypatch.setattr(agxOSG, "createAxes", record_axes)
    cfg = OpenPlxRigidBodyCfg(
        plx_cfg=OpenPLXLoadCfg(namespace=None, model_name="visual_body", model_path=model),
        body_name="body",
        material_name="VisibilityTest",
        cm_frame_visual=True,
        visible=visible,
    )
    scene_root = loader_module.root()
    # Keep the same Python wrapper so identity checks do not depend on SWIG equality.
    monkeypatch.setattr(loader_module, "root", lambda: scene_root)
    children = scene_root.getNumChildren()
    asset = cfg.class_type(cfg)
    try:
        # AGX maps the authored visual to a second, non-colliding geometry.
        assert len(asset.body.getGeometries()) == 2
        assert len(loads) == 1
        visual_root, map_visuals = loads[0]
        assert map_visuals == visible
        assert (visual_root is scene_root) == visible
        assert len(axes) == int(visible)
        if not visible:
            assert scene_root.getNumChildren() == children
    finally:
        asset.close()


@pytest.mark.parametrize("loader_visible", [False, True])
def test_hidden_body_copies_loader_configuration(sim_ctx, loader_visible):
    loads = []

    class RecordingLoader(OpenPLXLoad):
        def __init__(self, cfg):
            loads.append(cfg)
            super().__init__(cfg)

    caller_cfg = OpenPLXLoadCfg(
        class_type=RecordingLoader,
        namespace=None,
        model_name="cube",
        model_path=Path(__file__).parent / "data/openplx/cube.openplx",
        visible=loader_visible,
    )
    cfg = OpenPlxRigidBodyCfg(
        plx_cfg=caller_cfg,
        body_name="cube_body",
        material_name="VisibilityTest",
        visible=False,
    )
    asset = cfg.class_type(cfg)
    try:
        assert len(loads) == 1
        assert loads[0] is not cfg.plx_cfg
        assert loads[0].visible is False
        assert loads[0] == cfg.plx_cfg.replace(visible=False)
        assert cfg.plx_cfg.visible is loader_visible
        assert caller_cfg.visible is loader_visible
    finally:
        asset.close()

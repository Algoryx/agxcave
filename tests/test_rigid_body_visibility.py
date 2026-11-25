"""Visual suppression is independent of whether headless AGX maps OSG nodes."""

from pathlib import Path
from types import SimpleNamespace

import agxOSG
import pytest

from agxcave.agxenvs.assets import BoxRigidBodyCfg, OpenPlxRigidBodyCfg
from agxcave.agxenvs.assets import openplx_load as loader_module
from agxcave.agxenvs.assets.openplx_load import OpenPLXLoad
from agxcave.agxenvs.assets.openplx_load_cfg import OpenPLXLoadCfg
from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.sim.simulation_cfg import SimulationCfg
from agxcave.agxenvs.utils.cleanup import CleanupStack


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
    with CleanupStack() as cleanup:
        asset = cfg.class_type(cfg)
        cleanup.callback(asset.close)
        geometry = asset.body.getGeometries()[0]
        assert (agxOSG.findGeometryNode(geometry, sim_ctx.root) is not None) == visible
        assert len(axes) == int(visible)


@pytest.mark.parametrize("visible", [False, True])
def test_imported_visibility_controls_loader_root_and_cm_axes(sim_ctx, tmp_path, monkeypatch, visible):
    model = tmp_path / "cube.openplx"
    model.write_text(
        """cube is Physics3D.System:
    cube_body is Physics3D.Bodies.RigidBody:
        geometry is Physics3D.Geometries.Box:
            size: {2.0, 2.0, 2.0}
        visual is Visuals.Geometries.Box:
            size: {2.0, 2.0, 2.0}
        inertia.mass: 1.0
""",
        encoding="utf-8",
    )
    loads = []
    axes = []
    load_file = sim_ctx.app.loadOpenPlxFile
    create_axes = agxOSG.createAxes

    def record_load(path, visual_root, options):
        loads.append(visual_root)
        return load_file(path, visual_root, options)

    def record_axes(*args):
        axes.append(args)
        return create_axes(*args)

    monkeypatch.setattr(loader_module, "application", lambda: SimpleNamespace(loadOpenPlxFile=record_load))
    monkeypatch.setattr(agxOSG, "createAxes", record_axes)
    cfg = OpenPlxRigidBodyCfg(
        plx_cfg=OpenPLXLoadCfg(namespace=None, model_name="cube", model_path=model),
        body_name="cube_body",
        material_name="VisibilityTest",
        cm_frame_visual=True,
        visible=visible,
    )
    scene_root = loader_module.root()
    # Keep the same Python wrapper so identity checks do not depend on SWIG equality.
    monkeypatch.setattr(loader_module, "root", lambda: scene_root)
    children = scene_root.getNumChildren()
    with CleanupStack() as cleanup:
        asset = cfg.class_type(cfg)
        cleanup.callback(asset.close)
        # AGX maps the authored visual to a second, non-colliding geometry.
        assert len(asset.body.getGeometries()) == 2
        assert len(loads) == 1
        visual_root = loads[0]
        assert (visual_root is scene_root) == visible
        assert len(axes) == int(visible)
        if not visible:
            assert visual_root is None
            assert scene_root.getNumChildren() == children


@pytest.mark.parametrize("authored_visuals", [False, True])
@pytest.mark.parametrize("debug_enabled", [False, True])
def test_hidden_openplx_preserves_debug_renderer_with_graphics(tmp_path, authored_visuals, debug_enabled):
    model = Path(__file__).parent / "data/openplx/cube.openplx"
    if authored_visuals:
        model_text = model.read_text(encoding="utf-8")
        model_text += """        visual is Visuals.Geometries.Box:
            size: {2.0, 2.0, 2.0}
"""
        model = tmp_path / "visual_cube.openplx"
        model.write_text(model_text, encoding="utf-8")

    # Initialize graphics without opening a window; render_interval=0 would miss the fallback.
    with CleanupStack() as cleanup:
        ctx = SimulationContext(SimulationCfg(headless=True, render_interval=1), agx_args=None)
        cleanup.callback(ctx.close)
        root = ctx.root
        assert root is not None, "Graphics initialization must create a scene root."
        # Existing scene visuals must not affect the hidden import's behavior.
        other_cfg = BoxRigidBodyCfg()
        other = other_cfg.class_type(other_cfg)
        cleanup.callback(other.close)
        ctx.app.setEnableDebugRenderer(debug_enabled)
        ctx.step(render=True)
        assert ctx.app.getEnableDebugRenderer() == debug_enabled
        children = root.getNumChildren()

        cfg = OpenPlxRigidBodyCfg(
            plx_cfg=OpenPLXLoadCfg(namespace=None, model_name="cube", model_path=model),
            body_name="cube_body",
            material_name="VisibilityTest",
            cm_frame_visual=True,
            visible=False,
        )
        asset = cfg.class_type(cfg)
        cleanup.callback(asset.close)
        assert ctx.app.getEnableDebugRenderer() == debug_enabled
        assert asset.body.getGeometries()[0].getEnable()
        assert any(body == asset.body for body in ctx.sim.getRigidBodies())
        ctx.step(render=True)
        assert ctx.app.getEnableDebugRenderer() == debug_enabled
        assert root.getNumChildren() == children
        for geometry in asset.body.getGeometries():
            assert agxOSG.findGeometryNode(geometry, root) is None
            if not debug_enabled:
                for shape in geometry.getShapes():
                    proxy = ctx.sim.getRenderManager().findShapeProxy(shape)
                    assert proxy is None or not proxy.getEnable()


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
    with CleanupStack() as cleanup:
        asset = cfg.class_type(cfg)
        cleanup.callback(asset.close)
        assert len(loads) == 1
        assert loads[0] is not cfg.plx_cfg
        assert loads[0].visible is False
        assert loads[0] == cfg.plx_cfg.replace(visible=False)
        assert cfg.plx_cfg.visible is loader_visible
        assert caller_cfg.visible is loader_visible

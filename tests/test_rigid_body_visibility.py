"""Asset visuals respect rendering availability, visibility, and CM axes settings."""

from pathlib import Path

import agxRender
import pytest

from agxcave.agxenvs.assets import BoxRigidBodyCfg, OpenPlxRigidBodyCfg
from agxcave.agxenvs.assets import openplx_load as loader_module
from agxcave.agxenvs.assets.openplx_load import OpenPLXLoad
from agxcave.agxenvs.assets.openplx_load_cfg import OpenPLXLoadCfg
from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.sim.simulation_cfg import SimulationCfg
from agxcave.agxenvs.utils.cleanup import CleanupStack


@pytest.mark.parametrize("visible", [False, True])
@pytest.mark.parametrize("render_interval", [0, 3])
def test_primitive_visibility_controls_visuals_and_cm_axes(sim_ctx, monkeypatch, visible, render_interval):
    monkeypatch.setattr(sim_ctx, "_render_interval", render_interval)
    axes = []
    create_axes = agxRender.createAxes

    def record_axes(*args):
        axes.append(args)
        return create_axes(*args)

    monkeypatch.setattr(agxRender, "createAxes", record_axes)
    cfg = BoxRigidBodyCfg(cm_frame_visual=True)
    if not visible:
        cfg.visible = False
    with CleanupStack() as cleanup:
        asset = cfg.class_type(cfg)
        cleanup.callback(asset.close)
        geometry = asset.body.getGeometries()[0]
        assert agxRender.findVisual(geometry).isValid() == (visible and render_interval > 0)
        assert len(axes) == int(visible and render_interval > 0)


def test_empty_texture_override_creates_plain_body_visual(sim_ctx, monkeypatch):
    monkeypatch.setattr(sim_ctx, "_render_interval", 1)
    cfg = BoxRigidBodyCfg(color=(0.2, 0.3, 0.4))
    cfg.from_dict({"texture_file": ""})
    # Fail before entering native texture loading if empty paths regress to Path(".").
    assert cfg.texture_file is None
    with CleanupStack() as cleanup:
        asset = cfg.class_type(cfg)
        cleanup.callback(asset.close)
        visual = agxRender.findVisual(asset.body.getGeometries()[0])
        assert visual.isValid()
        assert agxRender.getBaseColorTexturePath(visual) == ""
        assert tuple(agxRender.getBaseColor(visual)) == pytest.approx((*cfg.color, 1))


@pytest.mark.parametrize("visible", [False, True])
@pytest.mark.parametrize("render_interval", [0, 3])
def test_imported_visibility_controls_visuals_and_cm_axes(sim_ctx, tmp_path, monkeypatch, visible, render_interval):
    monkeypatch.setattr(sim_ctx, "_render_interval", render_interval)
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
    load_file = loader_module.agxRenderOpenPLX.loadOpenPlxFile
    create_axes = agxRender.createAxes

    def record_load(simulation, path, options):
        loads.append((simulation, path))
        return load_file(simulation, path, options)

    def record_axes(*args):
        axes.append(args)
        return create_axes(*args)

    monkeypatch.setattr(loader_module.agxRenderOpenPLX, "loadOpenPlxFile", record_load)
    monkeypatch.setattr(agxRender, "createAxes", record_axes)
    cfg = OpenPlxRigidBodyCfg(
        plx_cfg=OpenPLXLoadCfg(namespace=None, model_name="cube", model_path=model),
        body_name="cube_body",
        material_name="VisibilityTest",
        cm_frame_visual=True,
        visible=visible,
    )
    with CleanupStack() as cleanup:
        asset = cfg.class_type(cfg)
        cleanup.callback(asset.close)
        # AGX maps the authored visual to a second, non-colliding geometry.
        assert len(asset.body.getGeometries()) == 2
        assert len(loads) == 1
        assert loads[0] == (sim_ctx.sim, str(model))
        assert len(axes) == int(visible and render_interval > 0)
        assert sum(agxRender.findVisual(geometry).isValid() for geometry in asset.body.getGeometries()) == 1
        for geometry in asset.body.getGeometries():
            visual = agxRender.findVisual(geometry)
            assert visual.isValid() == (not geometry.getEnableCollisions())
            if visual.isValid():
                assert agxRender.getVisualVisible(visual) == visible


def test_externally_managed_simulation_preserves_visual_creation(sim_ctx, monkeypatch):
    monkeypatch.setattr(SimulationContext, "_singleton", None)
    cfg = BoxRigidBodyCfg()
    with CleanupStack() as cleanup:
        asset = cfg.class_type(cfg)
        cleanup.callback(asset.close)
        assert agxRender.findVisual(asset.body.getGeometries()[0]).isValid()


@pytest.mark.requires_gpu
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

    # Check authored-only rendering with graphics initialized, without opening a window.
    with CleanupStack() as cleanup:
        ctx = SimulationContext(SimulationCfg(headless=True, render_interval=1), agx_args=None)
        cleanup.callback(ctx.close)
        # Existing scene visuals must retain their visibility across the hidden import.
        other_cfg = BoxRigidBodyCfg()
        other = other_cfg.class_type(other_cfg)
        cleanup.callback(other.close)
        other_visual = agxRender.findVisual(other.body.getGeometries()[0])
        agxRender.setEnableDebugRendering(debug_enabled)
        ctx.step(render=True)
        assert agxRender.getEnableDebugRendering() == debug_enabled

        cfg = OpenPlxRigidBodyCfg(
            plx_cfg=OpenPLXLoadCfg(namespace=None, model_name="cube", model_path=model),
            body_name="cube_body",
            material_name="VisibilityTest",
            cm_frame_visual=True,
            visible=False,
        )
        asset = cfg.class_type(cfg)
        cleanup.callback(asset.close)
        assert agxRender.getEnableDebugRendering() == debug_enabled
        assert asset.body.getGeometries()[0].getEnable()
        assert any(body == asset.body for body in ctx.sim.getRigidBodies())
        ctx.step(render=True)
        assert agxRender.getEnableDebugRendering() == debug_enabled
        assert agxRender.getVisualVisible(other_visual)
        assert sum(agxRender.findVisual(geometry).isValid() for geometry in asset.body.getGeometries()) == int(
            authored_visuals
        )
        for geometry in asset.body.getGeometries():
            visual = agxRender.findVisual(geometry)
            # The loader only renders authored visuals. Collision geometry
            # remains available to the independent debug renderer.
            assert visual.isValid() == (authored_visuals and not geometry.getEnableCollisions())
            if visual.isValid():
                assert not agxRender.getVisualVisible(visual)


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

import subprocess
import sys
from typing import cast

import pytest

try:
    import agxcave.agxenvs.scene.scene_decorator as scene_decorator_module
    from agxcave.agxenvs.scene import InteractiveScene, InteractiveSceneCfg, SceneDecoratorCfg
    from agxcave.agxenvs.utils.cleanup import CleanupStack
    from agxcave.agxenvs.scene.scene_decorator import SceneDecorator, StepContext
except Exception:
    pytest.skip(
        "AGX Dynamics bindings are required to import SceneDecorator.",
        allow_module_level=True,
    )


def test_environment_map_is_disabled_by_default(monkeypatch):
    cfg = SceneDecoratorCfg()
    assert cfg.environment_map is None
    assert cfg.sky_box is None
    assert cfg.environment_map_intensity == 0.984
    assert "enable_shaders" not in cfg.to_dict()
    removed = []
    renderer = scene_decorator_module.agxRender
    monkeypatch.setattr(renderer, "removeEnvironmentMap", lambda: removed.append(True))
    monkeypatch.setattr(renderer, "setEnvironmentMap", lambda *_: pytest.fail("Default scene must not load an HDR"))
    monkeypatch.setattr(renderer, "createHudText", lambda *_: object())
    SceneDecorator(cfg)
    assert removed == [True]


@pytest.mark.requires_gpu
@pytest.mark.parametrize(
    "cfg", [SceneDecoratorCfg(), SceneDecoratorCfg(environment_map_intensity=0.36)], ids=["default", "custom"]
)
@pytest.mark.parametrize("previous_intensity", [0.23, 1.0])
def test_scene_without_map_applies_its_own_intensity(cfg, previous_intensity):
    from agxcave.agxenvs.sim import SimulationCfg, SimulationContext

    renderer = scene_decorator_module.agxRender
    with CleanupStack() as cleanup:
        sim_ctx = SimulationContext(SimulationCfg(headless=True, render_interval=1), agx_args=[])
        cleanup.callback(sim_ctx.close)

        # AGX Render reports the updated sky intensity only after rendering a frame.
        sim_ctx.render()
        cleanup.callback(sim_ctx.render)
        cleanup.callback(renderer.setEnvironmentMapIntensity, renderer.getEnvironmentMapIntensity())
        renderer.setEnvironmentMapIntensity(previous_intensity)
        sim_ctx.render()
        assert renderer.getEnvironmentMapIntensity() == pytest.approx(previous_intensity)

        scene = InteractiveScene(InteractiveSceneCfg(scene_decorator=cfg), sim_ctx)
        cleanup.callback(scene.close)
        sim_ctx.render()
        assert not renderer.getEnvironmentMap()
        assert renderer.getEnvironmentMapIntensity() == pytest.approx(cfg.environment_map_intensity)


def test_effect_defaults_match_a_fresh_agxrender_process():
    # A subprocess avoids settings modified by other tests or previously loaded scenes.
    script = """
import agxRender
from agxcave.agxenvs.scene.scene_decorator_cfg import SceneDecoratorCfg
cfg = SceneDecoratorCfg().to_dict()
getters = {
    "enable_bloom": "getEnableBloom",
    "enable_fog": "getEnableFog",
    "enable_ssgi": "getEnableSSGI",
    "enable_ssr": "getEnableSSR",
    "enable_raytraced_diffuse": "getEnableRaytracedDiffuse",
    "enable_surfel_gi": "getEnableSurfelGI",
    "enable_ddgi": "getEnableDDGI",
    "hud_visible": "getHudVisible",
    "shadow_map_resolution": "getShadowMapResolution",
    "enable_eye_adaption": "getEnableEyeAdaption",
}
for field, getter in getters.items():
    assert cfg[field] == vars(agxRender)[getter](), field
assert cfg["enable_depth_of_field"] == agxRender.getDepthOfField().enabled
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_configures_renderer_decorator(monkeypatch):
    calls = []
    monkeypatch.setattr(
        scene_decorator_module.agxRender, "setBackgroundColor", lambda color: calls.append(("color", color))
    )
    monkeypatch.setattr(
        scene_decorator_module.agxRender, "setEnableLogo", lambda enabled: calls.append(("logo", enabled))
    )
    monkeypatch.setattr(
        scene_decorator_module.agxRender, "setEnableShadows", lambda enabled: calls.append(("shadows", enabled))
    )
    monkeypatch.setattr(scene_decorator_module.agxRender, "createHudText", lambda *_: object())

    SceneDecorator(SceneDecoratorCfg(enable_logo=True, enable_shadows=True))

    assert sorted(name for name, _ in calls) == ["color", "logo", "shadows"]
    assert ("logo", True) in calls
    assert ("shadows", True) in calls


@pytest.mark.parametrize("enabled", [False, True])
def test_render_settings_apply_explicit_flags(monkeypatch, enabled):
    renderer = scene_decorator_module.agxRender
    calls = {}
    for method in (
        "setEnableBloom",
        "setEnableFog",
        "setEnableSSGI",
        "setEnableSSR",
        "setEnableRaytracedDiffuse",
        "setEnableSurfelGI",
        "setEnableDDGI",
        "setHudVisible",
        "setShadowMapResolution",
        "setDepthOfField",
    ):
        monkeypatch.setattr(renderer, method, lambda value, method=method: calls.update({method: value}))
    dof = renderer.DepthOfFieldSettings()
    dof.focusDistance = 7.25
    monkeypatch.setattr(renderer, "getDepthOfField", lambda: dof)
    cfg = SceneDecoratorCfg(
        enable_shadows=False,
        enable_bloom=enabled,
        enable_fog=enabled,
        enable_ssgi=enabled,
        enable_ssr=enabled,
        enable_raytraced_diffuse=enabled,
        enable_surfel_gi=enabled,
        enable_ddgi=enabled,
        hud_visible=enabled,
        enable_depth_of_field=enabled,
        shadow_map_resolution=2048,
    )
    decorator = SceneDecorator.__new__(SceneDecorator)
    decorator.cfg = cfg
    decorator._configure_render_settings()
    assert calls["setShadowMapResolution"] == 2048
    assert calls["setDepthOfField"].enabled is enabled
    assert calls["setDepthOfField"].focusDistance == pytest.approx(7.25)
    assert all(
        value is enabled for name, value in calls.items() if name.startswith("setEnable") or name == "setHudVisible"
    )


@pytest.mark.parametrize("method", [0, 1])
def test_shadow_method_uses_the_installed_agx_enum(monkeypatch, method):
    renderer = scene_decorator_module.agxRender
    calls = []
    monkeypatch.setattr(renderer, "setShadowMethod", calls.append)
    decorator = SceneDecorator.__new__(SceneDecorator)
    decorator.cfg = SceneDecoratorCfg(shadow_method=method)
    decorator._configure_render_settings()
    assert calls == [renderer.ShadowMethod.SHADOW_MAPS if method == 0 else renderer.ShadowMethod.RAY_TRACED]


@pytest.mark.parametrize(
    "settings", [{"shadow_method": 2}, {"shadow_map_resolution": 0}, {"shadow_map_resolution": -1}]
)
def test_invalid_shadow_settings_fail_validation(settings):
    with pytest.raises(ValueError):
        SceneDecoratorCfg(**settings).validate()


def test_skybox_honors_configured_lighting_and_environment_intensity(monkeypatch):
    from agxcave.agxenvs.scene.sky_box_cfg import SkyBoxCfg

    calls = {}

    from agxcave.agxenvs.scene.sky_box import SkyBox

    class TestSkyBox(SkyBox):
        def __init__(self, cfg):
            calls["skybox"] = cfg.image_name

    renderer = scene_decorator_module.agxRender
    for method in (
        "setEnableLogo",
        "setEnableShadows",
        "setEnableEyeAdaption",
        "setExposure",
        "setLightDirection",
        "setLightColor",
        "setLightIntensity",
        "resetBackground",
        "setEnvironmentMapIntensity",
        "createHudText",
    ):
        monkeypatch.setattr(renderer, method, lambda *args, method=method: calls.update({method: args}))
    monkeypatch.setattr(renderer, "getDefaultSunLight", lambda: "key_light")
    cfg = SceneDecoratorCfg(
        sky_box=SkyBoxCfg(class_type=TestSkyBox, image_name="workshop", file_type=".jpg"),
        sun_direction=(0, 0, 2),
        sun_intensity=2.0,
        sun_color=(1.0, 0.98, 0.95, 1.0),
        environment_map_intensity=0.45,
    )
    SceneDecorator(cfg)
    assert calls["skybox"] == "workshop"
    assert calls["setLightIntensity"] == ("key_light", 2.0)
    direction = calls["setLightDirection"][1]
    assert (direction.x(), direction.y(), direction.z()) == pytest.approx((0, 0, 1))
    color = calls["setLightColor"][1]
    assert (color.x(), color.y(), color.z(), color.w()) == pytest.approx(cfg.sun_color)
    assert calls["setEnvironmentMapIntensity"] == (0.45,)
    assert "resetBackground" in calls


@pytest.mark.parametrize("show_info", [False, True])
def test_info_visibility_does_not_disable_the_camera_hud(monkeypatch, show_info):
    calls = []
    monkeypatch.setattr(scene_decorator_module.agxRender, "setHudText", lambda handle, text: calls.append(text))
    monkeypatch.setattr(
        scene_decorator_module.agxRender, "setHudVisible", lambda *_: pytest.fail("Must preserve the camera HUD")
    )
    decorator = SceneDecorator.__new__(SceneDecorator)
    decorator.cfg = SceneDecoratorCfg(info_to_screen=show_info)
    decorator._hud = scene_decorator_module.agxRender.HudTextHandle()
    decorator.on_context(StepContext(info=["Teleoperation controls"]))
    assert calls == ["Teleoperation controls" if show_info else ""]


def test_scene_constructs_configured_decorator_and_forwards_overlay_updates(sim_ctx):
    class CustomDecorator(SceneDecorator):
        def __init__(self, cfg):
            super().__init__(cfg)
            self.contexts = []

        def on_context(self, ctx):
            self.contexts.append(ctx)

    decorator_cfg = SceneDecoratorCfg(class_type=CustomDecorator)
    with CleanupStack() as cleanup:
        scene = InteractiveScene(InteractiveSceneCfg(scene_decorator=decorator_cfg), sim_ctx)
        cleanup.callback(scene.close)
        decorator = scene.scene_decorator
        assert isinstance(decorator, CustomDecorator)
        assert decorator.cfg is scene.cfg.scene_decorator
        context = StepContext(info=["custom decorator"])

        scene.update_overlay(context)

        assert decorator.contexts == [context]


def test_rectangular_lights_apply_config_and_are_released_with_scene(sim_ctx, monkeypatch):
    from agxcave.agxenvs.scene import RectangularLightCfg

    renderer = scene_decorator_module.agxRender
    native_create = renderer.createRectangularLight
    created = []

    def create_light(position, normal, right, width, height, color, intensity):
        created.append((position, width, height))
        return native_create(position, normal, right, width, height, color, intensity)

    monkeypatch.setattr(renderer, "createRectangularLight", create_light)
    cfg = InteractiveSceneCfg(
        viewer=None,
        scene_decorator=SceneDecoratorCfg(
            rectangular_lights={
                "ceiling": RectangularLightCfg(position=(0.2, 0.4, 2.5), width=1.2, height=0.5, intensity=10.0)
            }
        ),
    )
    scene = InteractiveScene(cfg, sim_ctx)
    try:
        light = scene.scene_decorator._lights["ceiling"]
        assert light.isValid()
        # Light world transforms are updated by rendering, which this headless
        # test does not start. Verify the forwarded placement and real handle lifetime.
        position, width, height = created[0]
        assert (width, height) == (1.2, 0.5)
        assert (position.x(), position.y(), position.z()) == pytest.approx((0.2, 0.4, 2.5))
        assert renderer.getLightIntensity(light) == pytest.approx(10.0)
    finally:
        scene.close()
    assert renderer.getLightIntensity(light) == -1.0
    scene.scene_decorator.close()
    assert scene.scene_decorator._lights == {}


def test_scene_decorator_rolls_back_lights_when_environment_map_fails(sim_ctx, monkeypatch):
    from agxcave.agxenvs.scene import RectangularLightCfg
    from agxcave.agxenvs.sim import SimulationContext

    renderer = scene_decorator_module.agxRender
    native_create = renderer.createRectangularLight
    created = []

    def create_light(*args):
        light = native_create(*args)
        assert light.isValid()
        created.append(light)
        return light

    monkeypatch.setattr(renderer, "createRectangularLight", create_light)
    monkeypatch.setattr(renderer, "setEnvironmentMap", lambda _: False)
    cfg = InteractiveSceneCfg(
        scene_decorator=SceneDecoratorCfg(
            environment_map="unavailable.hdr",
            rectangular_lights={"first": RectangularLightCfg(), "second": RectangularLightCfg()},
        ),
    )
    borrowed_context = SimulationContext.create_from_agx_env(sim_ctx.sim, render_interval=0)
    with CleanupStack() as cleanup:
        with pytest.raises(RuntimeError, match=r"^agxRender could not load environment map: unavailable\.hdr$"):
            scene = InteractiveScene(cfg, borrowed_context)
            cleanup.callback(scene.close)

        assert len(created) == 2
        assert [renderer.getLightIntensity(light) for light in created] == [-1.0, -1.0]
        sim_ctx.step()


@pytest.mark.parametrize("rollback", [False, True], ids=["close", "rollback"])
def test_standalone_scene_releases_only_its_hud_text(sim_ctx, monkeypatch, rollback):
    import agx

    from agxcave.agxenvs.sim import SimulationContext

    renderer = scene_decorator_module.agxRender
    borrowed_context = SimulationContext.create_from_agx_env(sim_ctx.sim, render_interval=0)
    scene_huds = []

    def create_viewer(scene: InteractiveScene) -> None:
        hud = scene.scene_decorator._hud
        scene_huds.append(hud)
        assert renderer.setHudText(hud, "Scene overlay")
        if rollback:
            raise RuntimeError("viewer initialization failed")

    monkeypatch.setattr(InteractiveScene, "_create_viewer", create_viewer)
    with CleanupStack() as cleanup:
        caller_hud = renderer.createHudText("Caller overlay", agx.Vec2f(0.1, 0.1))
        cleanup.callback(renderer.destroyHudText, caller_hud)
        cfg = InteractiveSceneCfg()
        with CleanupStack() as scene_cleanup:
            if rollback:
                with pytest.raises(RuntimeError, match="^viewer initialization failed$"):
                    scene = InteractiveScene(cfg, borrowed_context)
                    scene_cleanup.callback(scene.close)
            else:
                scene = InteractiveScene(cfg, borrowed_context)
                scene_cleanup.callback(scene.close)

        assert len(scene_huds) == 1
        assert not renderer.setHudText(scene_huds[0], "Closed scene overlay")
        assert renderer.setHudText(caller_hud, "Updated caller overlay")


def test_decorator_releases_lights_if_hud_cleanup_raises(sim_ctx, monkeypatch):
    from agxcave.agxenvs.scene import RectangularLightCfg

    renderer = scene_decorator_module.agxRender
    destroy_hud = renderer.destroyHudText

    def destroy_hud_then_raise(hud):
        assert destroy_hud(hud)
        raise RuntimeError("HUD cleanup failed")

    monkeypatch.setattr(renderer, "destroyHudText", destroy_hud_then_raise)
    cfg = SceneDecoratorCfg(rectangular_lights={"ceiling": RectangularLightCfg(intensity=10.0)})
    with CleanupStack() as cleanup:
        decorator = SceneDecorator(cfg)
        cleanup.callback(decorator.close)
        light = decorator._lights["ceiling"]
        assert renderer.getLightIntensity(light) == pytest.approx(10.0)

        with pytest.raises(RuntimeError, match="^HUD cleanup failed$"):
            decorator.close()

        assert renderer.getLightIntensity(light) == -1.0
        assert decorator._lights == {}


def test_rectangular_lights_survive_yaml_roundtrip_and_overrides():
    from omegaconf import OmegaConf
    from agxcave.agxenvs.scene import RectangularLightCfg

    cfg = SceneDecoratorCfg(rectangular_lights={"ceiling": RectangularLightCfg(intensity=10.0)})
    reference = cfg.copy()
    serialized = OmegaConf.create(cfg.to_dict())
    overridden = OmegaConf.merge(serialized, {"rectangular_lights": {"ceiling": {"intensity": 7.0}}})
    restored = OmegaConf.to_container(OmegaConf.create(OmegaConf.to_yaml(overridden)), resolve=True)
    reference.from_dict(cast(dict[str, object], restored))
    assert isinstance(reference.rectangular_lights["ceiling"], RectangularLightCfg)
    assert reference.rectangular_lights["ceiling"].intensity == 7.0
    assert cfg.rectangular_lights["ceiling"].intensity == 10.0


@pytest.mark.parametrize("settings", [{"width": 0}, {"height": -1}, {"intensity": -1}])
def test_rectangular_light_rejects_invalid_dimensions_and_intensity(settings):
    from agxcave.agxenvs.scene import RectangularLightCfg

    with pytest.raises(ValueError):
        RectangularLightCfg(**settings).validate()

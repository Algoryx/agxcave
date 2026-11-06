import pytest

try:
    import agxcave.agxenvs.scene.scene_decorator as scene_decorator_module
    from agxcave.agxenvs.scene import InteractiveScene, InteractiveSceneCfg, SceneDecoratorCfg
    from agxcave.agxenvs.scene.scene_decorator import SceneDecorator, StepContext
except Exception:
    pytest.skip(
        "AGX Dynamics bindings are required to import SceneDecorator.",
        allow_module_level=True,
    )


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


def test_scene_constructs_configured_decorator_and_forwards_overlay_updates(sim_ctx):
    class CustomDecorator(SceneDecorator):
        def __init__(self, cfg):
            super().__init__(cfg)
            self.contexts = []

        def on_context(self, ctx):
            self.contexts.append(ctx)

    decorator_cfg = SceneDecoratorCfg(class_type=CustomDecorator)
    scene = InteractiveScene(InteractiveSceneCfg(scene_decorator=decorator_cfg), sim_ctx)
    try:
        decorator = scene.scene_decorator
        assert isinstance(decorator, CustomDecorator)
        assert decorator.cfg is scene.cfg.scene_decorator
        context = StepContext(info=["custom decorator"])

        scene.update_overlay(context)

        assert decorator.contexts == [context]
    finally:
        scene.close()

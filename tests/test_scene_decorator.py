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


class _SceneDecorator:
    def __init__(self, shaders_enabled: bool):
        self.shaders_enabled = shaders_enabled
        self.shader_state_calls = []

    def setBackgroundColor(self, _color):
        pass

    def setEnableLogo(self, _enabled):
        pass

    def getEnableShaderState(self):
        return self.shaders_enabled

    def setEnableShaderState(self, enabled):
        self.shader_state_calls.append(enabled)

    def setEnableShadows(self, _enabled):
        pass

    def setShadowMethod(self, _method):
        pass

    def setFontSize(self, _size):
        pass


class _Application:
    def __init__(self, scene_decorator):
        self.scene_decorator = scene_decorator

    def getSceneDecorator(self):
        return self.scene_decorator


@pytest.mark.parametrize(
    ("initial_state", "configured_state", "expected_calls"),
    [
        (True, False, []),
        (False, True, [True]),
        (False, False, [False]),
    ],
)
def test_use_shaders_argument_takes_precedence(monkeypatch, initial_state, configured_state, expected_calls):
    scene_decorator = _SceneDecorator(initial_state)
    app = _Application(scene_decorator)
    monkeypatch.setattr(scene_decorator_module, "application", lambda: app)

    SceneDecorator(SceneDecoratorCfg(enable_shaders=configured_state))

    assert scene_decorator.shader_state_calls == expected_calls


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

import pytest

try:
    import agxcave.agxenvs.scene.scene_decorator as scene_decorator_module
    from agxcave.agxenvs.scene import SceneDecoratorCfg
    from agxcave.agxenvs.scene.scene_decorator import SceneDecorator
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

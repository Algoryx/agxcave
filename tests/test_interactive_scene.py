from types import SimpleNamespace

import pytest
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.scene.gravity_cfg import UniformGravityFieldCfg
from agxcave.agxenvs.scene import InteractiveSceneCfg, InteractiveScene
from agxcave.agxenvs.assets.articulation import Articulation

try:
    import agx
    import agxOSG
    import agxSDK
except Exception as exc:
    raise RuntimeError(
        "AGX Dynamics bindings are required for tests in test_interactive_scene.py. "
        "Install AGX and ensure the environment is configured."
    ) from exc


def test_uniform_gravity_scene(
    simulation: agxSDK.Simulation,
    application: agxOSG.ExampleApplication,
):
    @configclass
    class SceneCfg(InteractiveSceneCfg):
        gravity = UniformGravityFieldCfg(z=-1.62)

    scene = InteractiveScene(cfg=SceneCfg(), sim=simulation, app=application, root=application.getSceneRoot())
    scene._build_scene()
    gravity = simulation.getUniformGravity()
    assert agx.equivalent(agx.Vec3(0, 0, -1.62), gravity), "Uniform gravity not set correctly"


def test_interactive_scene_reset_only_calls_asset_reset():
    reset_calls: list[str] = []

    class Resettable:
        def reset(self):
            reset_calls.append("asset")

    class ResettableSensor:
        def reset(self):
            reset_calls.append("sensor")

    scene = InteractiveScene.__new__(InteractiveScene)
    scene.terrain = None
    scene.assets = {"asset": Resettable()}
    scene.sensors = {"sensor": ResettableSensor()}

    scene.reset()

    assert reset_calls == ["asset", "sensor"]


def test_articulation_reset_resets_joint_interface_after_restoring_state(monkeypatch: pytest.MonkeyPatch):
    calls: list[str] = []

    def fake_reset_bodies(_bodies, _transforms):
        calls.append("bodies")

    def fake_reset_constraints(_constraints, rebind=False):
        assert rebind is False
        calls.append("constraints")

    monkeypatch.setattr("agxcave.agxenvs.assets.articulation.reset_bodies", fake_reset_bodies)
    monkeypatch.setattr("agxcave.agxenvs.assets.articulation.reset_constraints", fake_reset_constraints)

    articulation = Articulation.__new__(Articulation)
    articulation._bodies = []
    articulation._body_transforms = []
    articulation._constraints = []
    articulation._assembly_transform = SimpleNamespace(
        getTranslate=lambda: "translate",
        getRotate=lambda: "rotate",
    )
    articulation._assembly = SimpleNamespace(
        setPosition=lambda value: calls.append(f"position:{value}"),
        setRotation=lambda value: calls.append(f"rotation:{value}"),
    )
    articulation.joint_interface = SimpleNamespace(reset=lambda: calls.append("joint_interface"))

    articulation.reset()

    assert calls == [
        "bodies",
        "constraints",
        "position:translate",
        "rotation:rotate",
        "joint_interface",
    ]


# TODO: Add the PointGravityField when it is possible to cast GravityField to PointGravityField in python.
# This requires updated AGX version with swig bindings for `.asPointGravityField()`
# def test_point_gravity_scene(simulation: agxSDK.Simulation, application: agxOSG.ExampleApplication):
#     @configclass
#     class SceneCfg(InteractiveSceneCfg):
#         gravity = PointGravityFieldCfg(x=0, y=0, z=0, magnitude=1.62)

#     scene = InteractiveScene(cfg = SceneCfg(), sim=simulation, app=application, root=application.getSceneRoot())
#     scene._build_scene()
#     gravity_field = simulation.getGravityField().asPointGravityField()
#     assert agx.equivalent(agx.Vec3(0, 0, 0), gravity_field.getCenter()), "Center of point gravity field is not set correctly"
#     assert agx.equivalent(1.62, gravity_field.getGravity()), "Magnitude is not set correctly"

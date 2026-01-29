from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.scene.gravity_cfg import UniformGravityFieldCfg, PointGravityFieldCfg
from agxcave.agxenvs.scene import InteractiveSceneCfg, InteractiveScene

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
        gravity = UniformGravityFieldCfg(z = -1.62)

    scene = InteractiveScene(cfg = SceneCfg(), sim=simulation, app=application, root=application.getSceneRoot())
    scene._build_scene()
    gravity = simulation.getUniformGravity()
    assert agx.equivalent(agx.Vec3(0, 0, -1.62), gravity), "Uniform gravity not set correctly"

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

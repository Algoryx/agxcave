# Viktor Wiberg | viktor.wiberg@algoryx.com

# INTERNAL DEBUG SCRIPT — NOT A PUBLIC ENTRY POINT.
# Autostepping sandbox to sanity-check lidar sensor with asset integration.

import math

import agx
import agxOSG
import agxRender
from agxPythonModules.utils.environment import simulation, application, root, init_app
from agxPythonModules.utils.callbacks import StepEventCallback as sec

from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator import KomatsuExcavator
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import (
    KOMATSU_EXCAVATOR_CFG,
    base_observer_name,
)
from agxcave.agxenvs.terrains.terrain_model import DeformableTerrain
from agxcave.agxenvs.terrains.terrain_model_cfg import DeformableTerrainCfg
from agxcave.agxenvs.terrains.heightfield_source_cfg import HeightfieldGeneratorCfg
from agxcave.agxenvs.sensors import Lidar, LidarCfg
from agxcave.agxenvs.terrains.heightfield_recipes_cfg import MountansInHorizonCfg
from agxcave.agxenvs.assets import MeshObjectCfg
from agxcave.agxenvs.assets import MeshObject


def build_scene():
    """
    Build a simple scene with a Komatsu Excavator, a terrain, a rock, and a lidar.
    NOTE: This is just for testing and debugging the excavator model and not the standard entry
    point when creating an environment.
    """

    # Read and set up forwarder from OpenPLX-file
    _ = KomatsuExcavator(KOMATSU_EXCAVATOR_CFG)

    # visualize the body frame. Helps to find the camera settings
    of = simulation().getObserverFrame(base_observer_name(KOMATSU_EXCAVATOR_CFG))
    agxOSG.createVisual(of, root(), 2)

    terrain_cfg = DeformableTerrainCfg(heightfield=HeightfieldGeneratorCfg(recipe=MountansInHorizonCfg()))
    terrain = DeformableTerrain(terrain_cfg)
    terrain.reset()

    # Add a stone
    stone_cfg = MeshObjectCfg(
        name="stone",
        mesh_file="convex_stones/convex_rock2.obj",
        scale=(0.0005, 0.0005, 0.0008),
        density=2000.0,
        color=(0.3, 0.3, 0.3),  # dark gray
        init_state=MeshObjectCfg.InitialStateCfg(pos=(0.1, 4, 0.5)),
        cm_frame_visual=True,
    )
    _ = MeshObject(stone_cfg)

    # --------- smoke test lidar ----------------------

    lidar_cfg = LidarCfg(
        origin_type="observer",
        origin_name=base_observer_name(KOMATSU_EXCAVATOR_CFG),
        origin_offset=(0.9, 0.74, 1.4),
        origin_rotation=(0.25 * math.pi, (0, 1, 0)),  # No rotate
        debug_vis=True,
    )
    lidar = Lidar(lidar_cfg)

    def _cb(_t):
        lidar.update(simulation().getTimeStep())
        point_data = lidar.data
        # lidar returns None when there are no point returnshits.
        print(f"Lidar data shape: {point_data.shape if point_data is not None else point_data}")
        return False

    sec.postCallback(_cb)

    application().getSceneDecorator().setBackgroundColor(agxRender.Color.LightSkyBlue().asVec4f())


def setup_camera(app: agxOSG.ExampleApplication):
    # Fix near and far plane of camera to remove some flickering
    camera_data = app.getCameraData()
    camera_data.eye = agx.Vec3(20.8527, 0.6231, 5.6902)
    camera_data.center = agx.Vec3(0.4578, 1.3170, 3.4971)
    camera_data.up = agx.Vec3(-0.1073, -0.0106, 0.9942)
    camera_data.nearClippingPlane = 0.1
    camera_data.farClippingPlane = 5000
    app.applyCameraData(camera_data)


if __name__ == "__main__":
    init = init_app(name=__name__, scenes=[(build_scene, "1")], onInitialized=setup_camera, autoStepping=True)

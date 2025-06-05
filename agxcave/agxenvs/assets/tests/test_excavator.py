# Viktor Wiberg | viktor.wiberg@algoryx.com

import numpy as np

import agx
import agxSDK
from agxPythonModules.utils.environment import init_app
from agxPythonModules.utils.environment import simulation, application, root

from agxcave.agxenvs.terrains import (
    TerrainGenerator,
    FlatTerrainCfg,
    TerrainGeneratorCfg,
)
from agxcave.agxenvs.assets.komatsu_excavator_cfg import KOMATSU_EXCAVATOR_CFG
from agxcave.agxenvs.assets.komatsu_excavator import KomatsuExcavator


# ----------------------------------------------------------------------
# Test controller
# ----------------------------------------------------------------------
def heuristic_control_policy(t: float) -> np.ndarray:
    if   t < 2.0:    return np.array([ 0.1, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0])
    elif t < 5.0:    return np.array([ 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0])
    elif t < 8.0:    return np.array([ 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0])
    elif t < 11.0:   return np.array([ 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0])
    elif t < 12.0:   return np.array([ 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, -0.1])
    elif t < 13.0:   return np.array([ 0.0, 0.0, 0.0, 0.0, 0.0, -0.1, 0.1])
    else:            return np.array([ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

class HeuristicStepListener(agxSDK.StepEventListener):
    """
    On every PRE_STEP, query sim time and drive the robot.
    """
    def __init__(self, robot):
        # PRE_STEP_EVENT will call our .pre() before each step
        super().__init__()
        self.robot = robot
        self.input_keys = ['_in_vel_l_boom_cyl',
                           '_in_vel_r_boom_cyl',
                           '_in_vel_arm_cyl',
                           '_in_vel_bucket_cyl',
                           '_in_vel_bucket_rot',
                           '_in_vel_left_tilt_cyl',
                           '_in_vel_right_tilt_cyl',
                           ]

    def pre(self, time: float):
        action = heuristic_control_policy(time)
        d_action = dict(zip(self.input_keys, action))

        for key, value in d_action.items():
            self.robot.signals.send(key, value)

    def post(self, time: float):
        self.robot.signals.update_outputs()
        for k, v in self.robot.signals.outputs.items():
            if isinstance(v, float):
                print(f"{k}: {v}")
            else:
                print(f"{k}: {v.x()}, {v.y()}, {v.z()}")

# ----------------------------------------------------------------------
# Camera helper
# ----------------------------------------------------------------------
def apply_camera_data(app):
    camera_data = app.getCameraData()
    camera_data.eye = agx.Vec3(12.0938, -1.3302, 8.2053)
    camera_data.center = agx.Vec3(-0.4325, 2.9769, 2.0389)
    camera_data.up = agx.Vec3(-0.3772, 0.1981, 0.9047)
    camera_data.nearClippingPlane = 0.1
    camera_data.farClippingPlane = 5000
    app.applyCameraData(camera_data)

# ----------------------------------------------------------------------
# Scene builder
# ----------------------------------------------------------------------
def build_scene():
    sim  = simulation()
    scene_root = root()
    apply_camera_data(application())

    # 1) Flat terrain @ z=0
    terr_cfg = TerrainGeneratorCfg(
        terrain_type      = "generator",
        terrain_generator = FlatTerrainCfg(
        terrain_size_x = 30.0,
        terrain_size_y = 30.0,
        element_size   = 0.2,
        terrain_material="DIRT_1",
        height         = 0.0,
        )
    )
    _ = TerrainGenerator(
        cfg      = terr_cfg,
        osg_root = scene_root,
        sim      = sim,
    ).generate()

    # 2) Spawn the GenericRobot
    cfg = KOMATSU_EXCAVATOR_CFG
    robot = KomatsuExcavator(cfg, sim)
    robot.reset()

    # Set the number of threads
    agx.setNumThreads(8)

    # Set the simulation time step
    time_step = 0.01
    sim.setTimeStep(time_step)

    # 5) Test the heuristic into every sim step
    # attach our listener
    listener = HeuristicStepListener(robot)
    sim.add(listener)



init = init_app(
    name=__name__,
    scenes=[(build_scene, "1")],
    autoStepping=False,  # Default: False
    onInitialized=lambda app: print("App successfully initialized."),
    onShutdown=lambda app: print("App successfully shut down."),
)

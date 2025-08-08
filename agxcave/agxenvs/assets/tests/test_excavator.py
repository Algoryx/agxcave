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
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import KOMATSU_EXCAVATOR_CFG
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator import KomatsuExcavator


# ----------------------------------------------------------------------
# Test controller
# ----------------------------------------------------------------------
def heuristic_control_policy(t: float) -> np.ndarray:
    if t < 2.0:
        return np.array([-1, -1, 0.0, 0.0, 0.0, 0.0, 0.0])
    elif t < 4.0:
        return np.array([1, 1, 0.0, 0.0, 0.0, 0.0, 0.0])
    elif t < 6.0:
        return np.array([0.0, 0.0, 1, 0.0, 0.0, 0.0, 0.0])
    elif t < 8.0:
        return np.array([0.0, 0.0, -1, 0.0, 0.0, 0.0, 0.0])
    elif t < 10.0:
        return np.array([0.0, 0.0, 0.0, -1, 0.0, 0.0, 0.0])
    elif t < 12.0:
        return np.array([0.0, 0.0, 0.0, 1, 0.0, 0.0, 0.0])
    elif t < 16.0:
        return np.array([0.0, 0.0, 0.0, 0.0, np.pi, 0.0, 0.0])
    elif t < 20.0:
        return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1, -1])
    elif t < 24.0:
        return np.array([0.0, 0.0, 0.0, 0.0, 0.0, -1, 1])
    else:
        return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])


class HeuristicStepListener(agxSDK.StepEventListener):
    """
    On every PRE_STEP, query sim time and drive the robot.
    """

    def __init__(self, robot):
        # PRE_STEP_EVENT will call our .pre() before each step
        super().__init__()
        self.robot = robot
        self.input_signals = [
            "boom_l_cyl_vel_input",
            "boom_r_cyl_vel_input",
            "arm_cyl_vel_input",
            "bucket_cyl_vel_input",
            "bucket_rot_vel_input",
            "tilt_l_cyl_vel_input",
            "tilt_r_cyl_vel_input",
        ]
        hinge_names = [
            "KomatsuExcavator.BoomHingeRight",
            "KomatsuExcavator.Hinge4",
            "KomatsuExcavator.Hinge28",
            "KomatsuExcavator.Hinge18",
            "KomatsuExcavator.TiltRotHinge",
        ]
        self.hinge_joints = {hn: robot._assembly.getConstraint(hn) for hn in hinge_names}
        self.hinge_ranges = {hn: [+np.inf, -np.inf] for hn in hinge_names}

    def pre(self, time: float):
        action = heuristic_control_policy(time)
        d_action = dict(zip(self.input_signals, action))

        for key, value in d_action.items():
            self.robot.signals.send(key, value)

    def post(self, time: float):
        outputs = self.robot.signals.output_values
        for k, v in outputs.items():
            print(f"{k}: {v}")
        for k, v in self.hinge_joints.items():
            hinge = v.asHinge()
            angle = hinge.getAngle()
            c_min, c_max = self.hinge_ranges[k] 
            self.hinge_ranges[k] = [min(c_min, angle), max(c_max, angle)]

        print(self.hinge_ranges)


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
    sim = simulation()
    scene_root = root()
    apply_camera_data(application())

    # 1) Flat terrain @ z=0
    terr_cfg = TerrainGeneratorCfg(
        terrain_type="generator",
        terrain_generator=FlatTerrainCfg(
            terrain_size_x=30.0,
            terrain_size_y=30.0,
            element_size=0.2,
            terrain_material="DIRT_1",
            height=0.0,
        ),
    )
    _ = TerrainGenerator(
        cfg=terr_cfg,
        osg_root=scene_root,
        sim=sim,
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

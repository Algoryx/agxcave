# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

import sys
import numpy as np

import agx, agxCollide, agxOSG, agxSDK, agxPython, agxTerrain, agxIO
from agxRender import Color

from agxcave.agxenvs.sim.tools import sim as default_sim
from agxcave.agxenvs.sim.tools import app as default_app
from agxcave.agxenvs.sim.tools import root as default_root
from agxcave.agxenvs.terrains import (
    TerrainGenerator,
    FlatTerrainCfg,
    TerrainGeneratorCfg,
)
from agxcave.agxenvs.assets.robot_cfg import GENERIC_ROBOT_CFG
from agxcave.agxenvs.assets.robot import GenericRobot


# ----------------------------------------------------------------------
# Test controller
# ----------------------------------------------------------------------
def heuristic_control_policy(t: float) -> np.ndarray:
    if   t < 2.0:    return np.array([ 0.0,  -.01])
    elif t < 3.0:    return np.array([.01,   0.])
    elif t < 7.0:    return np.array([ 0.,  0.01])
    elif t < 10.0:   return np.array([ -0.01,   0.0])
    elif t < 13.5:   return np.array([ 0.01,  -0.0])
    else:            return np.array([ 0.0,   0.0])

class HeuristicStepListener(agxSDK.StepEventListener):
    """
    On every PRE_STEP, query sim time and drive the robot.
    """
    def __init__(self, robot):
        # PRE_STEP_EVENT will call our .pre() before each step
        super().__init__()
        self.robot = robot

    def pre(self, time: float):
        # time is the simulation timestamp
        # a1, a2 = heuristic_control_policy(time)
        # assume your robot cfg has cfg.action_joints = ["bottomMiddle","middleTop"]
        #for name, val in zip(self.robot.cfg.action_joints, (a1, a2)):
            # set each joint’s speed
            #self.robot.set_joint_speed(name, val)
        action = heuristic_control_policy(time)
        #print("action", action)
        for name, tau_max, a in zip(self.robot.cfg.action_joints, self.robot.cfg.hinge_force_ranges, action):            
            self.robot.set_torque(name, float(a) * tau_max)
        tool_position = self.robot.get_tool_position()
        print("tool_position", tool_position)
        #self.robot.sim.schedulePostEvent(self.robot.clear_all_torque)
# ----------------------------------------------------------------------
# Camera helper
# ----------------------------------------------------------------------
def init_camera():
    app = agxPython.getContext().environment.getApplication()
    # top‐down view
    eye    = agx.Vec3(0, -20, 15)
    center = agx.Vec3(0,   0,  0)
    up     = agx.Vec3.Z_AXIS()
    app.setCameraHome(eye, center, up)
    cd = app.getCameraData()
    cd.nearClippingPlane = 0.1
    cd.farClippingPlane  = 100.0
    app.applyCameraData(cd)

# ----------------------------------------------------------------------
# Scene builder
# ----------------------------------------------------------------------
def buildScene():
    sim  = default_sim()
    root = default_root()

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
    terrain = TerrainGenerator(
        cfg      = terr_cfg,
        osg_root = root,
        sim      = sim,
    ).generate()

    # 2) Spawn the GenericRobot
    cfg = GENERIC_ROBOT_CFG
    print("cfg.action_joints",cfg.action_joints)
    robot = GenericRobot(cfg,sim)


    # 3) Print out all joint angles and speeds
    print("\n=== Initial joint states ===")
    for name in cfg.joint_names:
        print("name",name)
        hinge = robot.joints[name]
        angle = hinge.getAngle()
        speed = hinge.getCurrentSpeed()
        print(f"  {name:12s} → angle={angle: .3f}, speed={speed: .3f}")

    # 4) Print link positions of a couple of key bodies
    print("\n=== Body positions ===")
    for link in ("plate", "head", "headPlate"):
        pos = robot.bodies[link].getPosition()
        print(f"  {link:10s} at {pos}")

    # Set the number of threads 
    agx.setNumThreads(8)

    # Set the simulation time step
    time_step = 0.005
    sim.setTimeStep(time_step)

    # 5) Test the heuristic into every sim step
    # attach our listener
    listener = HeuristicStepListener(robot)
    sim.add(listener)

        
    # 7) Finally, position camera and hand over control to the GUI
    init_camera()
    

def main(args):
    # Create an application with graphics etc.
    app = default_app()

    # Create a command line parser. sys.executable will point to python executable
    # in this case, because getArgumentName(0) needs to match the C argv[0] which
    # is the name of the program running
    argParser = agxIO.ArgumentParser([sys.executable] + args)

    app.addScene(argParser.getArgumentName(1), "buildScene", ord('1'), True)

    # Call the init method of ExampleApplication
    # It will setup the viewer, windows etc.
    if app.init(argParser):
        app.run()
    else:
        print("An error occurred while initializing ExampleApplication.")


# Entry point when this script is loaded with python
if agxPython.getContext() is None:
    init = agx.AutoInit()
    main(sys.argv)
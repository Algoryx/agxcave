import sys

import agx, agxIO, agxPython, agxOSG

from agxcave.agxenvs.sim.tools import sim as default_sim
from agxcave.agxenvs.sim.tools import root as default_root

from agxcave.agxenvs.assets.asset_cfg import MeshObjectCfg
from agxcave.agxenvs.assets.robot_cfg import GENERIC_ROBOT_CFG
from agxcave.agxenvs.assets.cart_cfg import CART_CFG
from agxcave.agxenvs.common import VIEWER_CFG

from agxcave.agxenvs.terrains import TerrainGeneratorCfg, FlatTerrainCfg

from agxcave.agxenvs.scene import InteractiveSceneCfg, InteractiveScene
from agxcave.agxenvs.utils.configclass import configclass

@configclass
class PushSceneCfg(InteractiveSceneCfg):
    """Configuration for the scene with a robotic arm."""
    # viewer
    viewer = VIEWER_CFG
    # assets
    robot = GENERIC_ROBOT_CFG
    cart = CART_CFG 
    STONE_1_CFG = MeshObjectCfg(
        name       = "stone1",
        mesh_file  = "models/convex_stones/convex_rock2.obj",
        scale      = (0.001, 0.001, 0.005),
        density    = 2000.0,
        color      = (0.4, 0.4, 0.4),
        init_state = MeshObjectCfg.InitialStateCfg(pos=( 1, 0, 5)),
    )
    STONE_2_CFG = MeshObjectCfg(
        name       = "stone2",
        mesh_file  = "models/convex_stones/convex_rock5.obj",
        scale      = (0.001, 0.001, 0.005),
        density    = 2000.0,
        color      = (0.3, 0.3, 0.3),
        init_state = MeshObjectCfg.InitialStateCfg(pos=( 2, 0, 5)),
    )
    # terrain
    terrain = TerrainGeneratorCfg(
    terrain_type      = "generator",
    terrain_generator = FlatTerrainCfg(
            terrain_size_x   = 30.0,
            terrain_size_y   = 30.0,
            element_size     = 0.2,
            terrain_material = "DIRT_1",
            height           = 0.0,
        )
    )

# --- 2. the buildScene hook --------------------------------------------
def buildScene():
    scene = InteractiveScene(PushSceneCfg)
    robot = scene.get_asset("robot")
    cart  = scene.get_asset("stone2")
    print(f"[INFO] Robot hinge ‘{robot.cfg.action_joints[0]}’ angle is {robot.get_joint_speed(robot.cfg.action_joints[0]): .3f}")
    #print(f"[INFO] Cart initial Z-pos   is {cart.get_position().z(): .3f}")
    scene.reset()


def main(args):
    # Create an application with graphics etc.
    app =  agxOSG.ExampleApplication()# default_app()
   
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
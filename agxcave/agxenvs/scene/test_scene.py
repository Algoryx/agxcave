import sys

import agx, agxIO, agxPython, agxOSG

from agxcave.agxenvs.sim.tools import sim as default_sim
from agxcave.agxenvs.sim.tools import root as default_root
from agxcave.agxenvs.sim.tools import app as default_app

from agxcave.agxenvs.assets.robot import GenericRobot
from agxcave.agxenvs.assets.robot_cfg import GENERIC_ROBOT_CFG

from agxcave.agxenvs.assets.cart import Cart
from agxcave.agxenvs.assets.cart_cfg import CART_CFG

from agxcave.agxenvs.ui import Viewer
from agxcave.agxenvs.common import VIEWER_CFG

from agxcave.agxenvs.terrains import TerrainGeneratorCfg, FlatTerrainCfg
from agxcave.agxenvs.terrains import TerrainGenerator

from agxcave.agxenvs.scene import InteractiveSceneCfg
from agxcave.agxenvs.utils.configclass import configclass

@configclass
class PushSceneCfg(InteractiveSceneCfg):
    """Configuration for the scene with a robotic arm."""
    # viewer
    camera = VIEWER_CFG

    # assets
    robot = GENERIC_ROBOT_CFG
    cart = CART_CFG 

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

class InteractiveScene:
    def __init__(self, cfg):
        """Initializes the scene with the provided configuration."""
        
        print("[DEBUG] Initializing Push scene...")

        self.sim = default_sim()  # Global AGX simulation
        self.sim.setTimeStep(0.005)
        agx.setNumThreads(8)
        self.root = default_root() 
        self.cfg = cfg
        self._build_scene()
    
    def _build_scene(self):
        # Define the viewer
        self.viewer = Viewer(VIEWER_CFG, sim=self.sim)

        # Define the assets
        self.assets = {}
        # Process the cfg fields to add assets to the simulation
        print("the robot")
        self.assets['robot'] = GenericRobot(self.cfg.robot, self.sim)  # Add robot asset
        print("the cart")
        self.assets['cart'] = Cart(self.cfg.cart, self.sim) 

        # Define the terrain 
        self.terrain = TerrainGenerator(self.cfg.terrain, self.root, self.sim).generate()
        print("[DEBUG] Push scene initialization complete.")

    def reset(self):
        """Reset the scene to its initial state."""
        print("[DEBUG] Resetting Push scene...")
        for asset in self.assets.values():
            if hasattr(asset, 'reset'):
                asset.reset()

    def update(self, dt: float):
        """Update all assets in the scene."""
        print(f"[DEBUG] Updating Push scene with dt={dt}...")
        for asset in self.assets.values():
            if hasattr(asset, 'update'):
                asset.update(dt)

    def update(self, dt: float):
        """Update the scene."""
        print(f"[DEBUG] Updating scene with dt={dt}")
        # Update simulation (step simulation forward, etc.)
        pass

    def get_asset(self, name: str):
        """Return any asset by name."""
        return self.assets.get(name, None)


# --- 2. the buildScene hook --------------------------------------------
def buildScene():
    scene = InteractiveScene(PushSceneCfg)
    robot = scene.get_asset("robot")
    cart  = scene.get_asset("cart")
    print(f"[INFO] Robot hinge ‘{robot.cfg.action_joints[0]}’ angle is {robot.get_joint_speed(robot.cfg.action_joints[0]): .3f}")
    print(f"[INFO] Cart initial Z-pos   is {cart.get_position().z(): .3f}")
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
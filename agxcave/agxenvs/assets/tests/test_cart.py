# test_spawn_robot.py

import agx, agxCollide, agxOSG, agxSDK, agxPython, agxTerrain
from agxRender import Color

from agxcave.agxenvs.sim.tools import root, sim
from agxcave.agxenvs.terrains import (
    TerrainGenerator,
    FlatTerrainCfg,
    TerrainGeneratorCfg,
)
from agxcave.agxenvs.assets.cart_cfg import CART_CFG
from agxcave.agxenvs.assets.cart import Cart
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
    _sim  = sim()
    _root = root()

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
        osg_root = _root,
        sim      = _sim,
    ).generate()

    # 2) Spawn the GenericRobot
    cart = Cart(CART_CFG,_sim)

    # 3) Make each robot‐link collide with terrain
    print("Cart at", cart.get_position(), "Motor Speed:", cart.get_speed())

    # 4) Position camera & done
    init_camera()
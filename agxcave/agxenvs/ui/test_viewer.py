# test_viewer.py

import agx, agxCollide, agxOSG, agxSDK, agxPython, agxTerrain
from agxRender import Color

from agxcave.agxenvs.sim.tools import root, sim
from agxcave.agxenvs.terrains import (
    TerrainGenerator,
    FlatTerrainCfg,
    TerrainGeneratorCfg,
)
from agxcave.agxenvs.ui import Viewer
from agxcave.agxenvs.common import VIEWER_CFG

# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def create_visual(obj, color: Color = None):
    node = agxOSG.createVisual(obj, root())
    if color is not None:
        agxOSG.setDiffuseColor(node, color)
    return node

def create_cylinder(position: agx.Vec3):
    shape = agxCollide.Cylinder(0.5, 1.0)
    geometry = agxCollide.Geometry(shape)
    body = agx.RigidBody(geometry)
    body.setPosition(position)
    # rotate so axis points up
    body.setRotation(agx.EulerAngles(agx.PI_2, 0, 0))
    create_visual(body, Color(0.7, 0.2, 0.2))
    return body

# ----------------------------------------------------------------------
# Build scene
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


    # 2) Spawn a cylinder above the terrain
    cyl = create_cylinder(agx.Vec3(-3, -2, 5))
    _sim.add(cyl)

    # 3) Set up Viewer from config
    VIEWER_CFG.eye = ( -2.0, -9.0,  2.0)   # moved 2 m left and 1 m back
    VIEWER_CFG.center = ( 0.0,  0.0,  1.0)   # also shift look-at point
    viewer = Viewer(VIEWER_CFG, sim=_sim)
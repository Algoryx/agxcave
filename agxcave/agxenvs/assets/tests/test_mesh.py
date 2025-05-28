# test_spawn_stone.py
import math
import agx, agxCollide, agxTerrain, agxOSG, agxSDK, agxPython
from agxRender import Color

from agxcave.agxenvs.terrains import (
    TerrainGenerator,
    FlatTerrainCfg,
    TerrainGeneratorCfg
)
from agxcave.agxenvs.assets import MeshObject, MeshObjectCfg
from agxcave.agxenvs.sim.tools import sim as default_sim
from agxcave.agxenvs.sim.tools import root as default_root
# Helpers --------------------------------------------------

def init_camera():
    app = agxPython.getContext().environment.getApplication()
    # a top‐down angle
    eye    = agx.Vec3(0, -20, 15)
    center = agx.Vec3(0,   0,  0)
    up     = agx.Vec3.Z_AXIS()
    app.setCameraHome(eye, center, up)
    cd = app.getCameraData()
    cd.nearClippingPlane = 0.1
    cd.farClippingPlane  = 100
    app.applyCameraData(cd)

# Scene builder --------------------------------------------

def buildScene():
    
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
        osg_root = default_root(),
        sim      = default_sim(),
    ).generate()
    # 2) Spawn a stone mesh above the terrain
    # Spawn a gray stone
    stone_cfg = MeshObjectCfg(
        name       = "stone1",
        mesh_file  = "models/convex_stones/convex_rock5.obj",
        scale      = (0.002, 0.002, 0.002),
        density    = 2500.0,
        color      = (0.3, 0.3, 0.3),             # dark gray
        init_state = MeshObjectCfg.InitialStateCfg(pos=(0,0,5))
    )
    stone = MeshObject(stone_cfg, default_sim())
    #sim().add(stone.body)
    
    # set initial drop‐height
    stone.set_position(agx.Vec3(1.0, .0, .5))


    stone_cfg2 = MeshObjectCfg(
        name       = "stone2",
        mesh_file  = "models/convex_stones/convex_rock2.obj",
        scale      = (0.001, 0.001, 0.005),
        density    = 2000.0,
        color      = (0.3, 0.3, 0.3),             # dark gray
        init_state = MeshObjectCfg.InitialStateCfg(pos=(2,0,5))
    )
    stone2 = MeshObject(stone_cfg2, default_sim())
    #stone2.set_position(agx.Vec3(3.0, .0, .2))

    # 3) Add terrain renderer (already done by TerrainGenerator)
    #    and make sure stone collides with terrain material
    terr_mat     = terrain.getMaterial(agxTerrain.Terrain.MaterialType_TERRAIN)
    part_mat     = terrain.getMaterial(agxTerrain.Terrain.MaterialType_PARTICLE)
    stone_mat    = stone2.get_material()
    cm1 = default_sim().getMaterialManager().getOrCreateContactMaterial(stone_mat, terr_mat)
    cm2 = default_sim().getMaterialManager().getOrCreateContactMaterial(stone_mat, part_mat)
    default_sim().add(cm1)
    default_sim().add(cm2)

    # 4) Position camera
    init_camera()

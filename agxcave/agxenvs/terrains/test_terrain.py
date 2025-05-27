# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

import math
import agx
import agxCollide
import agxOSG
import agxSDK
import agxPython
import agxIO
from agxRender import Color
from agxcave.agxenvs.terrains import TerrainGenerator,SlopeTerrainCfg, LargePileCfg, GravelPileCfg, FlatTerrainCfg, TerrainGeneratorCfg, HeightFieldCfg, GaussianFnCfg

# Helpers

def root():
    return agxPython.getContext().environment.getSceneRoot()

def sim():
    return agxPython.getContext().environment.getSimulation()

def create_visual(obj, color=None):
    node = agxOSG.createVisual(obj, root())
    if color:
        agxOSG.setDiffuseColor(node, color)
    return node

# Initialize camera home for a good view

def init_camera():
    app = agxPython.getContext().environment.getApplication()
    app.setCameraHome(agx.Vec3(-10, -10, 10), agx.Vec3(), agx.Vec3.Z_AXIS())
    cd = app.getCameraData()
    cd.nearClippingPlane = 0.1
    cd.farClippingPlane = 100
    app.applyCameraData(cd)

# Build minimal scene

def buildScene():
    simulation =sim()
    root_ = root()
    # 1) Procedural terrain via generator
    terrain_cfg1 = TerrainGeneratorCfg(
        terrain_type="generator",
        terrain_generator=FlatTerrainCfg(
            terrain_size_x=20.0,
            terrain_size_y=20.0,
            element_size=0.1,
            terrain_material="DIRT_1",
            height=0.2  # uniform height
        )
    )
    terrain_cfg2 = TerrainGeneratorCfg(
        terrain_type="generator",
        terrain_generator=SlopeTerrainCfg(
            terrain_size_x=25.0,
            terrain_size_y=25.0,
            element_size=0.1,
            terrain_material="GRAVEL_1"
        )
    )
    terrain_cfg3 = TerrainGeneratorCfg(
        terrain_type="generator",
        terrain_generator=GravelPileCfg(
            terrain_size =  25.0,
            element_size =  0.22,
            terrain_material="DIRT_1"
        )
    )
    terrain_cfg4 = TerrainGeneratorCfg(
        terrain_type="generator",
        terrain_generator=LargePileCfg(
            terrain_size =  25.0,
            element_size =  0.22,
            terrain_material="DIRT_1"
        )
    )

    terrain_cfg5 = TerrainGeneratorCfg(
        terrain_type="generator",
        terrain_generator=HeightFieldCfg(
            # grid resolution: 256×256 samples
            resolution=(256, 256),
            # physical size: 30 m × 30 m
            size=(30.0, 30.0),
            # base offset of the heightfield in Z
            base_height=1.0,
            # enable the voxel renderer
            visual=True,
            # make the heightfield static
            static=True,
            # use a sand material from your AGX library
            library_material="GRAVEL_1",#"SAND_1",
            # here’s the actual shape of the bump:
            height_fn=GaussianFnCfg(
                amplitude=2.0,    # peak height of 2 m
                sigma_x=5.0,      # spread ±5 m in X
                sigma_y=5.0,      # spread ±5 m in Y
                center=(0.0, 0.0) # centered at the terrain origin
            )
        )
    )

    terrain = TerrainGenerator(cfg=terrain_cfg5, osg_root=root(), sim=sim()).generate()

    # 2) Drop a stone onto the terrain
    #rock, rock_material = create_rock(agx.Vec3(-4, 1, 10), rock_file="models/convex_stones/convex_rock5.obj")
    #simulation.add(rock)

    # 3) Position camera
    init_camera()
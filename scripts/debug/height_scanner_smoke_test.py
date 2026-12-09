"""Exercise the excavator-mounted height scanner in an interactive agxRender scene."""

import sys
from pathlib import Path

import agx
import agxRender

from agxcave.agxenvs.assets import MeshRigidBody, MeshRigidBodyCfg
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator import KomatsuExcavator
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import (
    KOMATSU_EXCAVATOR_CFG,
    bucket_edge_frame_name,
)
from agxcave.agxenvs.sensors import HeightScanner, HeightScannerCfg, SensorAnchorCfg
from agxcave.agxenvs.sim.simulation_cfg import SimulationCfg
from agxcave.agxenvs.sim.simulation_context import ExitException, SimulationContext
from agxcave.agxenvs.terrains.heightfield_recipes_cfg import MountansInHorizonCfg
from agxcave.agxenvs.terrains.heightfield_source_cfg import HeightfieldGeneratorCfg
from agxcave.agxenvs.terrains.terrain_model import DeformableTerrain
from agxcave.agxenvs.terrains.terrain_model_cfg import DeformableTerrainCfg


def build_scene() -> HeightScanner:
    robot = KomatsuExcavator(KOMATSU_EXCAVATOR_CFG)
    agxRender.createAxes(robot.cabin_frame.getFrame(), 2.0)

    terrain_cfg = DeformableTerrainCfg(
        name="TerrainGeometry", heightfield=HeightfieldGeneratorCfg(recipe=MountansInHorizonCfg())
    )
    terrain = DeformableTerrain(terrain_cfg)
    terrain.reset()

    # Add a stone. The height scanner won't see it.
    stone_cfg = MeshRigidBodyCfg(
        name="stone",
        mesh_file=Path("convex_stones/convex_rock2.obj"),
        mesh_type="convex",
        scale=(0.0005, 0.0005, 0.0008),
        density=2000.0,
        color=(0.3, 0.3, 0.3),  # dark gray
        init_state=MeshRigidBodyCfg.InitialStateCfg(pos=(0.1, 4, 0.5)),
        cm_frame_visual=True,
    )
    MeshRigidBody(stone_cfg)

    scanner_cfg = HeightScannerCfg(
        height_field_geometry_name="TerrainGeometry",
        anchor=SensorAnchorCfg(source_type="observer", source_name=bucket_edge_frame_name(KOMATSU_EXCAVATOR_CFG)),
        size=(1.0, 0.0),
        shape=(5, 1),
        offset=(-0.5, 0),
        debug_vis=True,
        update_terrain_heights_every="step",
    )

    return HeightScanner(scanner_cfg)


def setup_camera() -> None:
    agxRender.setBackgroundColor(agx.Color.LightSkyBlue().asVec4f())
    camera_data = agxRender.getCameraData()
    camera_data.eye = agx.Vec3(20.8527, 0.6231, 5.6902)
    camera_data.center = agx.Vec3(0.4578, 1.3170, 3.4971)
    camera_data.up = agx.Vec3(-0.1073, -0.0106, 0.9942)
    camera_data.nearClippingPlane = 0.1
    camera_data.farClippingPlane = 5000
    agxRender.applyCameraData(camera_data)


def main() -> None:
    sim_ctx = SimulationContext(SimulationCfg(), agx_args=sys.argv[1:])
    try:
        scanner = build_scene()
        setup_camera()

        while True:
            sim_ctx.step()
            scanner.update(sim_ctx.dt)
            _ = scanner.data  # Refresh the debug markers before drawing the frame.
            sim_ctx.render()
    except (ExitException, KeyboardInterrupt):
        pass
    finally:
        sim_ctx.close()


if __name__ == "__main__":
    main()

"""Exercise the excavator-mounted lidar in an interactive agxRender scene."""

import math
import sys
from contextlib import suppress
from pathlib import Path

import agx
import agxRender

from agxcave.agxenvs.assets import MeshRigidBody, MeshRigidBodyCfg
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator import KomatsuExcavator
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import (
    KOMATSU_EXCAVATOR_CFG,
    base_observer_name,
)
from agxcave.agxenvs.sensors import Lidar, LidarCfg, SensorAnchorCfg
from agxcave.agxenvs.sim.simulation_cfg import SimulationCfg
from agxcave.agxenvs.sim.simulation_context import ExitException, SimulationContext
from agxcave.agxenvs.terrains.heightfield_recipes_cfg import MountansInHorizonCfg
from agxcave.agxenvs.terrains.heightfield_source_cfg import HeightfieldGeneratorCfg
from agxcave.agxenvs.terrains.terrain_model import DeformableTerrain
from agxcave.agxenvs.terrains.terrain_model_cfg import DeformableTerrainCfg
from agxcave.agxenvs.utils.cleanup import CleanupStack


def build_scene(cleanup: CleanupStack) -> Lidar:
    robot = KomatsuExcavator(KOMATSU_EXCAVATOR_CFG)
    cleanup.callback(robot.close)
    agxRender.createAxes(robot.cabin_frame.getFrame(), 2.0)

    terrain_cfg = DeformableTerrainCfg(heightfield=HeightfieldGeneratorCfg(recipe=MountansInHorizonCfg()))
    terrain = DeformableTerrain(terrain_cfg)
    cleanup.callback(terrain.close)
    terrain.reset()

    # Add a stone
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
    stone = MeshRigidBody(stone_cfg)
    cleanup.callback(stone.close)

    lidar_cfg = LidarCfg(
        anchor=SensorAnchorCfg(
            source_type="observer",
            source_name=base_observer_name(KOMATSU_EXCAVATOR_CFG),
            sensor_offset=(0.9, 0.74, 1.4),
            sensor_rotation=(0.25 * math.pi, (0, 1, 0)),
            debug_vis=True,
        ),
    )
    lidar = Lidar(lidar_cfg)
    cleanup.callback(lidar.close)
    for asset in (robot, terrain, stone):
        lidar.attach_scene_geometry(asset.add_to_sensor_environment)

    return lidar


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
    with CleanupStack() as cleanup:
        sim_ctx = SimulationContext(SimulationCfg(), agx_args=sys.argv[1:])
        cleanup.callback(sim_ctx.close)
        lidar = build_scene(cleanup)
        setup_camera()
        _ = lidar.output  # Register the lidar output before the first physics step.

        with suppress(ExitException, KeyboardInterrupt):
            while True:
                sim_ctx.step()
                lidar.update(sim_ctx.dt)
                point_data = lidar.data
                print(f"Lidar data shape: {point_data.shape if point_data is not None else None}")
                sim_ctx.render()


if __name__ == "__main__":
    main()

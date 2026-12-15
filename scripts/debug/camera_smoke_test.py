"""Preview the image from a camera attached to a moving body."""

import math
import sys
from contextlib import suppress

import agx
import agxCollide
import agxRender
import agxSDK

from agxcave.agxenvs.assets import ASSETS_DIR
from agxcave.agxenvs.assets.openplx_load_cfg import OpenPLXWithSignalInterfaceCfg
from agxcave.agxenvs.sensors import OpenPLXCamera, OpenPLXCameraCfg, SensorAnchorCfg
from agxcave.agxenvs.sim.simulation_cfg import SimulationCfg
from agxcave.agxenvs.sim.simulation_context import ExitException, SimulationContext
from agxcave.agxenvs.utils.cleanup import CleanupStack


def build_scene(simulation: agxSDK.Simulation) -> OpenPLXCamera:
    floor = agxCollide.Geometry(agxCollide.Box(6.0, 6.0, 0.1))
    floor.setPosition(agx.Vec3(0.0, 0.0, -0.1))
    simulation.add(floor)
    agxRender.createVisual(floor)

    target = agxCollide.Geometry(agxCollide.Box(0.5, 0.5, 0.5))
    target.setPosition(agx.Vec3(0.0, 0.0, 0.5))
    simulation.add(target)
    agxRender.setBaseColor(agxRender.createVisual(target), agx.Color.Red().asVec4f())

    mount = agx.RigidBody("camera_mount")
    mount.setMotionControl(agx.RigidBody.KINEMATICS)
    mount.setPosition(-4.0, 0.0, 0.0)
    mount.setVelocity(agx.Vec3(0.0, 0.15, 0.0))
    simulation.add(mount)

    return OpenPLXCamera(
        OpenPLXCameraCfg(
            anchor=SensorAnchorCfg(
                source_type="body",
                source_name=mount.getName(),
                sensor_offset=(0.0, 0.0, 1.5),
                sensor_rotation=(math.atan2(1.0, 4.0), (0, 1, 0)),
                debug_vis=True,
            ),
            plx_cfg=OpenPLXWithSignalInterfaceCfg(
                namespace="AGXCaveCameras.Variants",
                model_path=ASSETS_DIR / "cameras/Variants/BasicCamera.openplx",
                model_name="BasicCamera",
                signal_interface_name="signal_interface",
            ),
            output_names=("color_output",),
        )
    )


def main() -> None:
    with CleanupStack() as cleanup:
        sim_ctx = SimulationContext(SimulationCfg(), agx_args=sys.argv[1:])
        cleanup.callback(sim_ctx.close)
        camera = build_scene(sim_ctx.sim)
        cleanup.callback(camera.close)
        viewer = agxRender.getCameraData()
        viewer.eye = agx.Vec3(-7.0, -8.0, 5.0)
        viewer.center = agx.Vec3(-1.0, -1.0, 0.5)
        viewer.up = agx.Vec3(0.0, 0.0, 1.0)
        agxRender.applyCameraData(viewer)
        _ = camera.data  # Register the preview and capture output before stepping.

        with suppress(ExitException, KeyboardInterrupt):
            while True:
                sim_ctx.step(render=True)
                camera.update(sim_ctx.dt)


if __name__ == "__main__":
    main()

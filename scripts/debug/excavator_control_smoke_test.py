# Viktor Wiberg | viktor.wiberg@algoryx.com

# INTERNAL DEBUG SCRIPT — NOT A PUBLIC ENTRY POINT.
# Autostepping sandbox to sanity-check different control interfaces for the Komatsu excavator


import math

import agx
import agxOSG
import agxRender
from agxPythonModules.utils.environment import simulation, application, root, init_app
from agxPythonModules.utils.callbacks import StepEventCallback as sec

from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import KomatsuExcavatorCfg
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator import KomatsuExcavator
from agxcave.agxenvs.terrains.terrain_model import TerrainModel
from agxcave.agxenvs.terrains.terrain_model_cfg import TerrainModelCfg

from agxcave.agxenvs.assets.KomatsuExcavator.control_signals import (
    boom_force_input,
    arm_force_input,
    bucket_curl_force_input,
    bucket_rot_torque_input,
    bucket_tilt_force_input,
)


def build_scene():
    """
    Build a simple scene with a Komatsu Excavator and a terrain.
    NOTE: This is just for testing and debugging the excavator model and not the standard entry
    point when creating an environment.
    """

    # remove cabin walls and windows for better visibility
    excavator_cfg = KomatsuExcavatorCfg(
        clean_cabin=True, plx_signal_interface_name="prismatic_joint_effort"
    )
    # Read and set up forwarder from OpenPLX-file
    vehicle = KomatsuExcavator(excavator_cfg, simulation())

    terrain = TerrainModel(TerrainModelCfg(), root(), simulation())
    terrain.reset()

    # visualize the body frame. Helps to find the camera settings
    main_body = simulation().getRigidBody(f"{excavator_cfg.plx_model_name}.Body")
    agxOSG.createAxes(main_body, agx.AffineMatrix4x4(), root(), 2)

    # ---------- Example/test force/torque control inputs using sine functions ----------
    def sine_source(sink, vehicle, amp=1.0, period=5.0, phase=0.0):
        omega = math.tau / period
        return lambda t, A=amp, omega=omega, phi=phase: sink(vehicle, A * math.sin(omega * t + phi))

    boom_cb = sine_source(boom_force_input, vehicle, amp=1e5, period=5.0)
    arm_cb = sine_source(arm_force_input, vehicle, amp=-1e4, period=5.0)
    bucket_curl_cb = sine_source(bucket_curl_force_input, vehicle, amp=1e3, period=5.0)
    bucket_rot_cb = sine_source(bucket_rot_torque_input, vehicle, amp=1e2, period=1.0)
    bucket_tilt_cb = sine_source(bucket_tilt_force_input, vehicle, amp=1e3, period=3.0)

    # sec.preCallback(boom_cb)
    # sec.preCallback(arm_cb)
    # sec.preCallback(bucket_curl_cb)
    sec.preCallback(bucket_rot_cb)
    # sec.preCallback(bucket_tilt_cb)

    # Fix near and far plane of camera to remove some flickering
    camera_data = application().getCameraData()
    camera_data.eye = agx.Vec3(20.8527, 0.6231, 5.6902)
    camera_data.center = agx.Vec3(0.4578, 1.3170, 3.4971)
    camera_data.up = agx.Vec3(-0.1073, -0.0106, 0.9942)
    camera_data.nearClippingPlane = 0.1
    camera_data.farClippingPlane = 5000
    application().applyCameraData(camera_data)

    application().getSceneDecorator().setBackgroundColor(agxRender.Color.LightSkyBlue().asVec4f())


if __name__ == "__main__":
    init = init_app(name="__main__", scenes=[(build_scene, "1")], autoStepping=True)

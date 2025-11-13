# Viktor Wiberg | viktor.wiberg@algoryx.com
#
# INTERNAL DEBUG SCRIPT — NOT A PUBLIC ENTRY POINT.
# Autostepping sandbox to sanity-check different control interfaces for the Komatsu excavator

import argparse

import agx
import agxSDK
import agxRender
from agxPythonModules.utils.environment import simulation, application, root, init_app

from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import KomatsuExcavatorCfg
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator import KomatsuExcavator
from agxcave.agxenvs.terrains.terrain_model import TerrainModel
from agxcave.agxenvs.terrains.terrain_model_cfg import TerrainModelCfg


def build_scene():
    """
    Simple scene with a Komatsu Excavator on a terrain and try the selected control interface.
    Drive one joint at a time for 'duration' seconds with amplitude 'amplitude'.
    """

    args = parse_args()

    excavator_cfg = KomatsuExcavatorCfg(plx_signal_interface_name=args.iface)
    vehicle = KomatsuExcavator(excavator_cfg)

    terrain = TerrainModel(TerrainModelCfg(), root(), simulation())
    terrain.reset()

    class SequenceController(agxSDK.StepEventListener):
        """
        Drives one joint at a time for a fixed duration. Then exits the app.
        """
        def __init__(self, vehicle, joints, amplitude: float, seg_duration: float):
            super().__init__()
            self.ci = vehicle.control_interface
            self.joints = joints
            self.amp = float(amplitude)
            self.seg_duration = float(seg_duration)
            self.segment_start = None
            self.idx = 0

        def post(self, time: float):
            if self.segment_start is None:
                self.segment_start = time

            # done?
            if self.idx >= len(self.joints):
                simulation().remove(self)
                application().stop()
                return

            # current joint
            joint = self.joints[self.idx]
            elapsed = time - self.segment_start

            if elapsed < self.seg_duration:
                self.ci.send_actuation({joint: self.amp})
            else:
                # zero current, move to next
                self.ci.send_actuation({joint: 0.0})
                self.idx += 1
                self.segment_start = time

    # for effort we need a completely different scale
    amplitude = args.amplitude if args.iface != "prismatic_joint_effort" else args.amplitude * 1.0e6

    controller = SequenceController(
        vehicle=vehicle,
        joints=excavator_cfg.joint_names,
        amplitude=amplitude,
        seg_duration=args.duration,
    )
    # Register callback (called every step before integration)
    # simulation().add(controller)
    vehicle.control_interface.signals.send("bucket_rot_hinge_velocity_input", -10.0)
    # vehicle.control_interface.signals.send("boom_right_prismatic_velocity_input", -10.0)

    # Camera
    camera_data = application().getCameraData()
    camera_data.eye = agx.Vec3(20.8527, 0.6231, 5.6902)
    camera_data.center = agx.Vec3(0.4578, 1.3170, 3.4971)
    camera_data.up = agx.Vec3(-0.1073, -0.0106, 0.9942)
    camera_data.nearClippingPlane = 0.1
    camera_data.farClippingPlane = 5000
    application().applyCameraData(camera_data)
    application().getSceneDecorator().setBackgroundColor(agxRender.Color.LightSkyBlue().asVec4f())


def parse_args():
    p = argparse.ArgumentParser(description="Komatsu excavator control interface debug sandbox")
    p.add_argument(
        "--iface",
        choices=["prismatic_joint_velocity", "hinge_joint_velocity", "prismatic_joint_effort"],
        default="prismatic_joint_velocity",
        help="Select the OpenPLX signal interface to test",
    )
    p.add_argument(
        "--amplitude",
        type=float,
        default=0.2,
        help="Actuation value to send to each joint during its segment "
             "(velocity/effort depending on the interface)",
    )
    p.add_argument(
        "--duration",
        type=float,
        default=3.0,
        help="Seconds to actuate each joint before switching to the next",
    )
    return p.parse_args()

if __name__ == "__main__":
    init = init_app(name="__main__", scenes=[(build_scene, "1")], autoStepping=True)

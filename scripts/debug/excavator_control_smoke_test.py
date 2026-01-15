# Viktor Wiberg | viktor.wiberg@algoryx.com
#
# INTERNAL DEBUG SCRIPT.
# Autostepping sandbox to sanity-check different control interfaces for the Komatsu excavator
# Logs and prints the max and min ranges of actuators in specified joints.

import argparse
import logging
from typing import get_args

import agx
import agxSDK
import agxRender
from agxPythonModules.utils.environment import simulation, application, root, init_app

from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import (
    KomatsuExcavatorCfg,
    ExcavatorControlModels,
)
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator import KomatsuExcavator
from agxcave.agxenvs.terrains.terrain_model import TerrainModel
from agxcave.agxenvs.terrains.terrain_model_cfg import TerrainModelCfg

logging.basicConfig(level=logging.INFO, force=True)
logger = logging.getLogger(__name__)


def build_scene():
    """
    Simple scene with a Komatsu Excavator on a terrain and try the selected control interface.
    Drive one joint at a time for 'duration' seconds with amplitude 'amplitude'.
    """

    args = parse_args()

    excavator_cfg = KomatsuExcavatorCfg(plx_model_name=args.model)
    vehicle = KomatsuExcavator(excavator_cfg)

    terrain = TerrainModel(TerrainModelCfg(), root(), simulation())
    terrain.reset()

    class SequenceController(agxSDK.StepEventListener):
        """
        Drives one joint at a time for a fixed duration. Then exits the app.
        """

        def __init__(self, vehicle, joints, amplitude: list[float], seg_duration: float):
            super().__init__()
            self.ji = vehicle.joint_interface
            self.joints = joints
            self.amp = amplitude
            self.seg_duration = float(seg_duration)
            self.segment_start = None
            self.idx = 0

            joint_groups = [self.ji.joints[jname] for jname in joints]
            self.constraint_ranges = {}
            for jg in joint_groups:
                for j in jg.joints:
                    aname = j.constraint.getName()
                    self.constraint_ranges[aname] = (float("inf"), -float("inf"))

        def post(self, time: float):
            if self.segment_start is None:
                self.segment_start = time

            # done?
            if self.idx >= len(self.joints):
                simulation().remove(self)
                application().stop()
                for key, value in self.constraint_ranges.items():
                    print(f"{key:<60}: {value}")
                return

            # current joint
            joint = self.joints[self.idx]
            amp = self.amp[self.idx]
            elapsed = time - self.segment_start

            if elapsed < self.seg_duration:
                self.ji.send_actuation({joint: amp})
            else:
                # zero current, move to next
                self.ji.send_actuation({joint: 0.0})
                self.idx += 1
                self.segment_start = time

            self.get_range(joint)

        def get_range(self, joint: str) -> None:
            joint_group = self.ji.joints[joint]
            for a in joint_group.joints:
                aname = a.constraint.getName()
                lo, hi = self.constraint_ranges[aname]
                curr = a.position

                self.constraint_ranges[aname] = (
                    curr if curr < lo else lo,
                    curr if curr > hi else hi,
                )
            # for a in joint_group.actuated_joints:
            #     print(joint, a.effort)

    joints = args.joints or excavator_cfg.joint_names
    amps = args.amplitude

    if len(amps) == 1:
        amp = amps * len(joints)
    elif len(amps) == len(joints):
        amp = amps
    else:
        raise ValueError(f"--amplitude expects 1 value or {len(joints)} values")

    controller = SequenceController(
        vehicle=vehicle,
        joints=joints,
        amplitude=amp,
        seg_duration=args.duration,
    )
    # Register callback (called every step before integration)
    simulation().add(controller)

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
        "--model",
        choices=get_args(ExcavatorControlModels),
        default="HingeVelocityExcavator",
        help="Select the OpenPLX signal interface to test",
    )
    p.add_argument(
        "--amplitude",
        nargs="+",
        type=float,
        default=[0.2],
        help="Actuation value to send to each joint during its segment "
        "(velocity/effort depending on the interface)",
    )
    p.add_argument(
        "--duration",
        type=float,
        default=3.0,
        help="Seconds to actuate each joint before switching to the next",
    )
    p.add_argument(
        "--joints",
        nargs="+",
        type=str,
        default=None,
        help="Which joints to actuate. Defaults to those in the vehicle cfg (all)",
    )
    return p.parse_args()

if __name__ == "__main__":
    init = init_app(name="__main__", scenes=[(build_scene, "1")], autoStepping=True)

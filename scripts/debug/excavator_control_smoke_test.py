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
from agxcave.agxenvs.control.controllers import ImplicitJointControllerCfg
from agxcave.agxenvs.assets import ArticulationCfg
from agxcave.agxenvs.control.joint import JointType, JointState


logging.basicConfig(level=logging.INFO, force=True)
logger = logging.getLogger(__name__)


def build_scene():
    """
    Simple scene with a Komatsu Excavator on a terrain and try the selected control interface.
    Drive one joint at a time for 'duration' seconds with amplitude 'amplitude'.
    """

    args = parse_args()

    # excavator_cfg = KomatsuExcavatorCfg(plx_model_name=args.model)
    excavator_cfg = KomatsuExcavatorCfg(
        plx_model_name="HingeVelocityExcavator",
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos={
                "boom": 1.0,
                "arm": -2.0,
                "bucket_curl": -1.0,
            },
            prefer=JointType.HINGE,
        ),
        controllers={
            "boom": ImplicitJointControllerCfg(stiffness=5.0e5, damping=5.0e4),
            "arm": ImplicitJointControllerCfg(stiffness=None, damping=None),
            "bucket_curl": ImplicitJointControllerCfg(stiffness=None, damping=None),
            "bucket_rot": ImplicitJointControllerCfg(stiffness=None, damping=None),
            "bucket_tilt": ImplicitJointControllerCfg(stiffness=None, damping=None),
        },
    )
    terrain = TerrainModel(TerrainModelCfg(), root(), simulation())
    terrain.reset()

    vehicle = KomatsuExcavator(excavator_cfg)
    inactive_joint_names = [n for n in excavator_cfg.joint_names if n not in args.joints]
    vehicle.joint_interface.lock_joints(inactive_joint_names, True)
    # vehicle.reset()

    class SequenceController(agxSDK.StepEventListener):
        """
        Drives one joint at a time for a fixed duration. Then exits the app.
        """

        def __init__(
            self,
            vehicle,
            joints,
            amplitude: list[float],
            seg_duration: list[float],
        ):
            super().__init__()
            self.ji = vehicle.joint_interface
            self.joints = joints
            self.amp = amplitude
            self.seg_duration = seg_duration
            self.segment_start = None
            self.idx = 0

        def post(self, time: float):
            if self.segment_start is None:
                self.segment_start = time

            # done?
            if self.idx >= len(self.joints):
                simulation().remove(self)
                application().stop()

            # current joint
            joint_name = self.joints[self.idx]
            amp = self.amp[self.idx]
            dur = self.seg_duration[self.idx]
            elapsed = time - self.segment_start

            if elapsed < dur:
                self.ji.set_target({joint_name: JointState(velocity=0.2)})
            else:
                # zero current, move to next
                self.ji.set_target({joint_name: JointState(position=0.0)})
                self.idx += 1
                self.segment_start = time

    joints = args.joints or excavator_cfg.joint_names
    amps = args.amplitude
    durations = args.duration

    if len(amps) == 1:
        amp = amps * len(joints)
    elif len(amps) == len(joints):
        amp = amps
    else:
        raise ValueError(f"--amplitude expects 1 value or {len(joints)} values")

    if len(durations) == 1:
        durations = durations * len(joints)

    controller = SequenceController(
        vehicle=vehicle,
        joints=joints,
        amplitude=amp,
        seg_duration=durations,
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
        nargs="+",
        type=float,
        default=[3.0],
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

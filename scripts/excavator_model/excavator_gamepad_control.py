"""
INTERNAL MODELLING SCRIPT.
Use this to validate offsets, ranges, and command directions against the real excavator.
It also helps verify actuator dynamics (especially prismatic kinematics).
NOTE: Run excavator_frames.py first to compute offsets/ranges and update the PLX file.
"""

import argparse
import logging

import agx
from agxPythonModules.utils.environment import init_app

from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import KOMATSU_EXCAVATOR_CFG

from scripts.excavator_model.modelling_utils import decorate_scene
from scripts.excavator_model.joint_overlay import JointOverlay
from scripts.excavator_model.gamepad_control import GamepadControl
from scripts.excavator_model.plot_window import PlotWindow

logging.basicConfig(level=logging.INFO, force=True)
logger = logging.getLogger(__name__)


"""
Joint   Positive u	Chamber	    Motion              joint range
Boom    extend      A           boom up             (-0.768, 1.430)
Arm     retract     B           arm pulls inward    (-2.616, -0.507)
Bucket	extend      A           bucket curl         (-2.180, 0.580)
"""


def parse_args():
    p = argparse.ArgumentParser(description="Komatsu excavator endpoint sweep")
    p.add_argument("--model", type=str, default="HingeVelocityExcavator", help="Excavator model.")
    p.add_argument(
        "--plot-joint",
        type=str,
        help="Joint to plot.",
    )
    return p.parse_args()


def build_scene():
    """
    Simple scene with a Komatsu Excavator to validate joint positions, ranges, and motions
    resulting from control commands.
    """

    args = parse_args()

    robot = KOMATSU_EXCAVATOR_CFG.class_type(KOMATSU_EXCAVATOR_CFG)
    robot.ref_body.setMotionControl(agx.RigidBody.STATIC)
    ji = robot.joint_interface

    control = GamepadControl(robot)

    decorate_scene()

    # from scripts.excavator_model.modelling_utils import print_contacting_bodies
    # from agxPythonModules.utils.callbacks import StepEventCallback as sec
    # sec.postCallback(lambda t: print_contacting_bodies())

    # Print stuff to screen
    overlay = JointOverlay()
    overlay.add_header("velocity command")
    for k in control.last_cmd:
        overlay.add_line(k, lambda k=k: control.last_cmd.get(k, float("nan")))

    overlay.add_blank()
    overlay.add_header("Hinge positions")
    overlay.add_line("boom_r", lambda: ji.position("boom_right_hinge_joint"))
    overlay.add_line("boom_l", lambda: ji.position("boom_left_hinge_joint"))
    overlay.add_line("arm", lambda: ji.position("arm_hinge_joint"))
    overlay.add_line("bucket_curl", lambda: ji.position("bucket_curl_hinge_joint"))
    overlay.add_line("slew", lambda: ji.position("slew_hinge_joint"))

    overlay.add_blank()
    overlay.add_header("Prismatic positions")
    overlay.add_line("boom_r", lambda: ji.position("boom_right_prismatic_joint"))
    overlay.add_line("boom_l", lambda: ji.position("boom_left_prismatic_joint"))
    overlay.add_line("arm", lambda: ji.position("arm_prismatic_joint"))
    overlay.add_line("bucket_curl", lambda: ji.position("bucket_curl_prismatic_joint"))

    if args.plot_joint is not None:
        plot = PlotWindow()
        joint_names = [args.plot_joint]
        for name in joint_names:
            plot.add_line(
                "Excavator Positions",
                f"{name} pos",
                lambda name=name: ji.position(name),
            )
            plot.add_line(
                "Excavator Velocities",
                f"{name} vel",
                lambda name=name: ji.velocity(name),
            )
            plot.add_line(
                "Excavator Velocities",
                f"{name} cmd",
                lambda name=name: float(control.last_cmd.get(name, 0.0)),
            )


if __name__ == "__main__":
    init = init_app(name="__main__", scenes=[(build_scene, "1")], autoStepping=True)

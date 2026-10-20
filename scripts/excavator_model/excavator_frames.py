"""
INTERNAL MODELLING SCRIPT.
Aligns zero references and joint ranges to the real excavator in two steps:
1) Place hinge joints at zero and compute observer-frame angle offsets.
2) Reload with offsets, remove ranges, and measure endpoints to set PLX ranges.
"""

import argparse
import logging
import math
from typing import Sequence

import agx
import agxOSG
import agxSDK
import agxRender
import agxUtil
from agxPythonModules.utils.callbacks import KeyboardCallback as KeyboardInput
from agxPythonModules.utils.environment import simulation, root, init_app

from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import KomatsuExcavatorCfg
from agxcave.agxenvs.assets import ArticulationCfg
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator import KomatsuExcavator

from scripts.excavator_model.modelling_utils import REAL_RANGES, decorate_scene
from scripts.excavator_model.joint_overlay import JointOverlay


logging.basicConfig(level=logging.INFO, force=True)
logger = logging.getLogger(__name__)


"""
Joint   Positive u	Chamber	Motion              Matches force table?
Boom    extend      A       boom up             ✔ A-side force is large and positive
Arm     retract     B       arm pulls inward    ✔ B-side force negative and strong
Bucket	extend      A       bucket curl         ✔ A-side force large and positive
"""


def build_scene():
    """
    Simple scene with a Komatsu Excavator to find offsets and joint ranges.
    """

    # args = parse_args()
    sim = simulation()

    # These are the joints we will consider. see KomatsuExcavatorCfg for all joints.
    joint_names = [
        "boom_right_hinge_joint",
        "boom_left_hinge_joint",
        "boom_right_prismatic_joint",
        "boom_left_prismatic_joint",
        "arm_hinge_joint",
        "arm_prismatic_joint",
        "bucket_curl_hinge_joint",
        "bucket_curl_prismatic_joint",
    ]

    # Set some initial angles
    init_angles = {
        "boom_left_hinge_joint": 0.0,
        "boom_right_hinge_joint": 0.0,
        "arm_hinge_joint": 0.0,
        "bucket_curl_hinge_joint": 0.0,
    }

    # Configure excavator without offsets in zero position for the hinges.
    robot = load_excavator(
        joint_names,
        init_angles=init_angles,
    )

    ##  Step one: Zero refernce of hinge joints.
    # reference observer
    base = sim.getObserverFrame("HingeVelocityExcavator.Body.B1_ObserverBase")
    b2 = sim.getObserverFrame("HingeVelocityExcavator.Boom.B2_ObserverBoom")
    b3 = sim.getObserverFrame("HingeVelocityExcavator.Arm.B3_ObserverArm")
    b4 = sim.getObserverFrame("HingeVelocityExcavator.TiltRotAttachmentPlate.B4_ObserverBucket")
    assert base is not None and b2 is not None and b3 is not None and b4 is not None

    frame_pairs = [
        (base, b2),  # boom_right_hinge_joint
        (base, b2),  # boom_left_hinge_joint
        (b2, b3),  # arm_hinge_joint
        (b3, b4),  # bucket_curl_hinge_joint
    ]

    # filter out the hinge joints
    hinge_joints = robot.joint_interface.hinge_joints
    hinge_joints = {
        name: hinge_joints[name] for name in joint_names if name in hinge_joints and name.endswith("hinge_joint")
    }

    joint_offsets = {joint: angle_between_x_axes(prev, nxt) for joint, (prev, nxt) in zip(hinge_joints, frame_pairs)}

    # remove the excavator from the simulation and reload it with the offsets.
    sim.cleanup(agxSDK.Simulation.CLEANUP_ALL, False)

    ## Step two: Find the new range to be set on the openplx model.
    sim.setUniformGravity(agx.Vec3())

    # Note that the range on the arm cannot be in the zero position.
    # Use the midpoint from the real vehicle.
    mid = {joint_name: sum(limits) / 2 for joint_name, limits in REAL_RANGES.items()}

    robot = load_excavator(joint_names, init_angles=mid, joint_offsets=joint_offsets)

    # We can't be sure of the ranges in the openPlx model. So I remove them,
    remove_joint_ranges(robot, joint_names)

    # disable self collisions here
    for rb in robot._bodies:
        if rb.getName == robot.ref_body.getName():
            continue
        agxUtil.setEnableCollisions(robot.ref_body, rb, False)

    # The range in the plx model is then old range - offset.
    new_plx_range: dict[str, tuple[float, ...]] = {
        k: tuple(x - joint_offsets[k] for x in REAL_RANGES[k]) for k in REAL_RANGES
    }

    # Now we add a guilistener so that we can place the joints in the limits, one at a time and look
    # at the resulting configuration.
    hinge_joint_names = [name for name in joint_names if name.endswith("hinge_joint")]
    _ = JointLimitGuiListener(
        robot,
        hinge_joint_names,
        ranges=REAL_RANGES,
    )

    print("\nJoint offsets (hinges)")
    print("---------------------")
    for name in sorted(joint_offsets):
        print(f"{name:40s}  offset={joint_offsets[name]: .6f}")

    print("\nPLX hinge ranges (set in model)")
    print("-------------------------------")
    for name in sorted(new_plx_range):
        lo, hi = new_plx_range[name]
        print(f"{name:40s}  range=({lo: .6f}, {hi: .6f})")

    render_observers(sim)
    decorate_scene()


def load_excavator(
    joint_names: Sequence[str],
    init_angles: dict[str, float] | None = None,
    joint_offsets: dict[str, float] | None = None,
) -> KomatsuExcavator:

    if init_angles is None:
        init_angles = dict.fromkeys(joint_names, 0.0)

    if joint_offsets is None:
        joint_offsets = {}

    excavator_cfg = KomatsuExcavatorCfg(
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos=init_angles,
            rebind=False,
        ),
    )
    excavator_cfg.plx_cfg.model_name = "HingeVelocityExcavator"
    excavator_cfg.plx_cfg.joint_offset = joint_offsets

    robot = KomatsuExcavator(excavator_cfg)
    robot.ref_body.setMotionControl(agx.RigidBody.STATIC)
    return robot


def remove_joint_ranges(robot: KomatsuExcavator, joint_names: Sequence[str]) -> None:
    for name in joint_names:
        joint = robot.joint_interface.joints[name]
        joint.range_limit = (-math.inf, math.inf)


def render_observers(sim: agxSDK.Simulation):
    for oframe in sim.getObserverFrames():
        agxOSG.createVisual(oframe, root(), 0.5)


def angle_between_x_axes(of_a: agx.ObserverFrame, of_b: agx.ObserverFrame) -> float:
    # World rotation of each frame
    qa = of_a.getRotation()
    qb = of_b.getRotation()

    # X axis in world for each frame and z for reference.
    xa = qa * agx.Vec3.X_AXIS()
    xb = qb * agx.Vec3.X_AXIS()
    zb = qb * agx.Vec3.Z_AXIS()

    # Signed angle around the second frame's Z axis.
    # Note: Vec3 * Vec3 is the dot product in AGX, not component-wise.
    dot = max(-1.0, min(1.0, xa * xb))
    angle = math.atan2(zb * xa.cross(xb), dot)
    return angle


def parse_args():
    p = argparse.ArgumentParser(description="Komatsu excavator frames debug sandbox")
    return p.parse_args()


class JointLimitGuiListener:
    def __init__(
        self,
        robot: KomatsuExcavator,
        joint_names: Sequence[str] | None = None,
        ranges: dict[str, tuple[float, ...]] | None = None,
        start_row: int = 0,
    ):
        self.robot = robot

        names = joint_names if joint_names is not None else robot.cfg.joint_names
        self.joint_names: list[str] = list(names)

        self._index = 0
        self._ranges = ranges or self._get_ranges()
        self._start_row = start_row
        self._overlay = JointOverlay(
            start_row=self._start_row,
            color=agxRender.Color.OrangeRed(),
        )

        self._bind_keys()
        self._render_overlay()

    def _get_ranges(self) -> dict[str, tuple[float, float]]:
        return self.robot.joint_interface.joint_range_limits(self.joint_names)

    def _bind_keys(self) -> None:
        KeyboardInput.bind(name="joint_prev", key="j", callback=self._on_prev)
        KeyboardInput.bind(name="joint_next", key="k", callback=self._on_next)
        KeyboardInput.bind(name="joint_low", key="l", callback=self._on_low)
        KeyboardInput.bind(name="joint_high", key="h", callback=self._on_high)

    def _render_overlay(self, message: str | None = None) -> None:
        name = self.joint_names[self._index]
        lo, hi = self._ranges[name]
        self._overlay.clear()
        self._overlay.add_header(f"Joint limit: {name} lo={lo:.4f} hi={hi:.4f}")
        self._overlay.add_header("Keys: j/k select, h low, l high")
        if message:
            self._overlay.add_header(message)
        else:
            self._overlay.add_blank()

    def _select(self, delta: int) -> None:
        self._index = (self._index + delta) % len(self.joint_names)
        self._render_overlay()

    def _apply_limit(self, use_high: bool) -> None:
        name = self.joint_names[self._index]
        lo, hi = self._ranges[name]
        target = hi if use_high else lo
        current = self.robot.joint_interface.positions(self.joint_names)
        current[name] = target
        self.robot.set_joint_positions(current)
        self._render_overlay(f"Set {name} to {'high' if use_high else 'low'}: {target:.4f}")

    def _on_prev(self, evt) -> None:
        if evt.down:
            self._select(-1)

    def _on_next(self, evt) -> None:
        if evt.down:
            self._select(1)

    def _on_low(self, evt) -> None:
        if evt.down:
            self._apply_limit(use_high=False)

    def _on_high(self, evt) -> None:
        if evt.down:
            self._apply_limit(use_high=True)


if __name__ == "__main__":
    init = init_app(name="__main__", scenes=[(build_scene, "1")], autoStepping=True)

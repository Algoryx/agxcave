from typing import Sequence

import agx
import agxRender
from agxPythonModules.utils.environment import simulation, application

from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator import KomatsuExcavator
from agxcave.agxenvs.assets import ArticulationCfg
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import KomatsuExcavatorCfg
from agxcave.agxenvs.control.controllers import JointControllerBaseCfg, ImplicitJointControllerCfg


# Hinge ranges taken from the real vehicle
REAL_RANGES: dict[str, tuple[float, ...]] = {
    "boom_right_hinge_joint": (-0.768, 1.430),
    "boom_left_hinge_joint": (-0.768, 1.430),
    "arm_hinge_joint": (-2.616, -0.507),
    "bucket_curl_hinge_joint": (-2.180, 0.580),
}


OBSERVER_NAMES = [
    "HingeVelocityExcavator.TiltRotMiddle.B5_ObserverTilt",
    "HingeVelocityExcavator.Arm.B3_ObserverArm",
    "HingeVelocityExcavator.Bucket.G_ObserverBucketEdge",
    "HingeVelocityExcavator.Bucket.B6_ObserverRoto",
    "HingeVelocityExcavator.Bucket.CuttingEdgeBegin",
    "HingeVelocityExcavator.Boom.B2_ObserverBoom",
    "HingeVelocityExcavator.TiltRotAttachmentPlate.B4_ObserverBucket",
    "HingeVelocityExcavator.Body.GNSS_Observer",
    "HingeVelocityExcavator.Body.B1_ObserverBase",
]


def load_excavator(
    model: str,
    joint_names: Sequence[str],
    init_angles: dict[str, float] | None = None,
    joint_offsets: dict[str, float] | None = None,
    controllers: dict[str, JointControllerBaseCfg] | None = None,
) -> KomatsuExcavator:

    if init_angles is None:
        init_angles = dict.fromkeys(joint_names, 0.0)

    if joint_offsets is None:
        joint_offsets = {}

    if controllers is None:
        controllers = {}
        for jname in joint_names:
            controllers[jname] = ImplicitJointControllerCfg(
                stiffness=None,
                damping=None,
                control_sign=1.0,
            )

    excavator_cfg = KomatsuExcavatorCfg(
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos=init_angles,
            rebind=False,
        )
    )
    excavator_cfg.controllers = controllers
    excavator_cfg.plx_cfg.model_name = model
    excavator_cfg.plx_cfg.joint_offset = joint_offsets
    if model != "PrismaticVelocityExcavator":
        excavator_cfg.joint_mappings = {}

    robot = KomatsuExcavator(excavator_cfg)
    robot.ref_body.setMotionControl(agx.RigidBody.STATIC)
    return robot


def print_contacting_bodies() -> None:
    contacts = simulation().getSpace().getGeometryContacts()  # type: ignore
    print(f"Contacting body pairs: {len(contacts)}")
    for idx, c in enumerate(contacts):
        rb0 = c.rigidBody(0)
        rb1 = c.rigidBody(1)
        name0 = rb0.getName() if rb0 is not None else "<None>"
        name1 = rb1.getName() if rb1 is not None else "<None>"
        print(f"[{idx:03d}] {name0} <-> {name1}")


def disable_range(robot: Articulation, *joint_names: str) -> None:
    for joint_name in joint_names:
        joint = robot.joint_interface.joints[joint_name]
        if joint.constraints.range is None:
            continue
        joint.constraints.range.setEnable(False)


def decorate_scene():
    camera_data = application().getCameraData()
    camera_data.eye = agx.Vec3(20.8527, 0.6231, 5.6902)
    camera_data.center = agx.Vec3(0.4578, 1.3170, 3.4971)
    camera_data.up = agx.Vec3(-0.1073, -0.0106, 0.9942)
    camera_data.nearClippingPlane = 0.1
    camera_data.farClippingPlane = 5000
    application().applyCameraData(camera_data)
    application().getSceneDecorator().setBackgroundColor(agxRender.Color.LightSkyBlue().asVec4f())

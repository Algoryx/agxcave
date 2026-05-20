from __future__ import annotations

from typing import Sequence, TYPE_CHECKING
import logging

import agx
import agxSDK

from agxcave.agxenvs.control.joint import Joint, JointType, AGXConstraints, Affine, AGXActuator
from agxcave.agxenvs.assets.openplx_cfg import BundleReadMode, RoboticsReadMode

if TYPE_CHECKING:
    from agxcave.agxenvs.assets import Articulation, ArticulationCfg


logger = logging.getLogger(__name__)


def build_joints(
    sim: agxSDK.Simulation,
    articulation: Articulation,
    joint_names: str | Sequence[str],
    read_mode: BundleReadMode = RoboticsReadMode(),
) -> list[Joint]:

    cfg: ArticulationCfg = articulation.cfg
    scene = articulation.openplx_result.scene()

    if isinstance(joint_names, str):
        joint_names = (joint_names,)
    joints: list[Joint] = []

    for joint_name in joint_names:
        plx_joint_name = f"{cfg.plx_model_name}.{joint_name}"

        constraint = find_agx_constraint_from(sim, joint_name, scene, suffix=read_mode.main_suffix)

        hinge = constraint.asHinge()
        prism = constraint.asPrismatic()

        if hinge is not None:
            joint_type = JointType.HINGE
        elif prism is not None:
            joint_type = JointType.PRISMATIC
        else:
            raise ValueError(f"Joint {joint_name!r} has neither hinge nor prismatic constraints")

        c1dof = hinge or prism

        agx_actuator = find_agx_actuator(sim, plx_joint_name, suffix=read_mode.actuator_suffix)
        range_controller = find_range(sim, plx_joint_name, suffix=read_mode.range_suffix)

        joint_scale = cfg.plx_cfg.joint_scale.get(joint_name, 1.0)
        joint_offset = cfg.plx_cfg.joint_offset.get(joint_name, 0.0)
        controller_cfg = cfg.controllers.get(joint_name)
        control_sign = controller_cfg.control_sign if controller_cfg is not None else 1.0

        joint = Joint(
            name=joint_name,
            group_name=joint_name,  # TODO how to handle this
            kind=joint_type,
            constraints=AGXConstraints(
                main=c1dof,
                actuator=agx_actuator,
                range=range_controller,
                lock=c1dof.getLock1D(),
            ),
            affine=Affine(scale=joint_scale, offset=joint_offset),
            control_sign=control_sign,
        )

        joints.append(joint)

    return joints


def find_agx_constraint_from(
    sim: agxSDK.Simulation,
    joint_name: str,
    plx_scene,
    suffixes: tuple[str, ...] = ("", ".mate"),
) -> agx.Constraint:
    last_tried = []

    for suffix in suffixes:
        plx_constraint_name = f"{joint_name}{suffix}"
        last_tried.append(plx_constraint_name)

        plx_obj = plx_scene.getObject(plx_constraint_name)
        if plx_obj is None:
            continue

        constraint_name = plx_obj.getName()
        constraint: agx.Constraint | None = sim.getConstraint(constraint_name)  # type: ignore
        if constraint is not None:
            return constraint

    raise KeyError(f"No constraint found for any of: {last_tried!r}")


def find_agx_actuator(
    sim: agxSDK.Simulation,
    base_name: str,
    suffix: str = ".actuator",
) -> AGXActuator | None:
    act_name = f"{base_name}{suffix}"
    c1dof: agx.Constraint1DOF | None = sim.getConstraint1DOF(act_name)  # type: ignore
    if c1dof is None:
        logger.warning("No actuator with name %r in simulation", act_name)
        return None

    actuator = c1dof.getMotor1D()
    if actuator is not None:
        return actuator

    return c1dof.getLock1D()


def find_range(
    sim: agxSDK.Simulation,
    base_name: str,
    suffix: str = ".range",
) -> agx.RangeController | None:
    range_name = f"{base_name}{suffix}"
    c1dof: agx.Constraint1DOF | None = sim.getConstraint1DOF(range_name)  # type: ignore

    if c1dof is None:
        return None

    return c1dof.getRange1D()

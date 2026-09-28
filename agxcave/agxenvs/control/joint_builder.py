from __future__ import annotations

from typing import Sequence, TYPE_CHECKING
import logging

import agx
import agxSDK

from agxcave.agxenvs.assets.openplx_load_cfg import BundleReadMode, RoboticsReadMode
from agxcave.agxenvs.control.joint import Joint, JointType, AGXConstraints, Affine, AGXActuator
from agxcave.agxenvs.utils.openplx import get_agx_name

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

    if isinstance(joint_names, str):
        joint_names = (joint_names,)
    joints: list[Joint] = []

    for joint_name in joint_names:
        constraint = find_agx_constraint_from(sim, articulation, joint_name=joint_name, suffix=read_mode.main_suffix)

        hinge = constraint.asHinge()
        prism = constraint.asPrismatic()

        if hinge is not None:
            joint_type = JointType.HINGE
        elif prism is not None:
            joint_type = JointType.PRISMATIC
        else:
            raise ValueError(f"Joint {joint_name!r} has neither hinge nor prismatic constraints")

        c1dof = hinge or prism

        agx_actuator = find_agx_actuator(sim, articulation, base_name=joint_name, suffix=read_mode.actuator_suffix)
        range_controller = find_range(sim, articulation, base_name=joint_name, suffix=read_mode.range_suffix)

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
            ),
            affine=Affine(scale=joint_scale, offset=joint_offset),
            control_sign=control_sign,
        )

        joints.append(joint)

    return joints


def find_agx_constraint_from(
    sim: agxSDK.Simulation,
    articulation: Articulation,
    joint_name: str,
    suffix: str = ".mate",
) -> agx.Constraint:
    plx_name = f"{joint_name}{suffix}"
    try:
        constraint_name = get_agx_name(articulation.openplx_result, plx_name)
    except KeyError as exception:
        raise RuntimeError(f"Constraint {plx_name} was not found in simulation.") from exception

    constraint: agx.Constraint | None = sim.getConstraint(constraint_name)
    if constraint is None:
        raise RuntimeError(f"Object {constraint_name!r} found in simulation is not a constraint)")
    return constraint


def find_agx_actuator(
    sim: agxSDK.Simulation,
    articulation: Articulation,
    base_name: str,
    suffix: str = ".actuator",
) -> AGXActuator | None:
    plx_name = f"{base_name}{suffix}"
    try:
        act_name = get_agx_name(articulation.openplx_result, plx_name)
    except KeyError as exception:
        logger.warning(f"Actuator {plx_name!r} was not found in simulation: {exception}")
        return None

    c1dof: agx.Constraint1DOF | None = sim.getConstraint1DOF(act_name)
    if c1dof is None:
        logger.warning(f"Object {act_name!r} found in simulation is not an actuator)")
        return None

    actuator = c1dof.getMotor1D()
    if actuator is not None:
        return actuator

    return c1dof.getLock1D()


def find_range(
    sim: agxSDK.Simulation,
    articulation: Articulation,
    base_name: str,
    suffix: str = ".range",
) -> agx.RangeController | None:
    try:
        range_name = get_agx_name(articulation.openplx_result, f"{base_name}{suffix}")
    except KeyError:
        return None

    c1dof: agx.Constraint1DOF | None = sim.getConstraint1DOF(range_name)
    if c1dof is None:
        return None

    return c1dof.getRange1D()

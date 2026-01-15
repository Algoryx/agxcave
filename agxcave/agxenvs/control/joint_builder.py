import logging

import agx
import agxSDK

from agxcave.agxenvs.control.joint import Joint, JointGroup, Affine
from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.assets import ArticulationCfg
from agxcave.agxenvs.control.signals import Signals


logger = logging.getLogger(__name__)


def build_joint_group(
    sim: agxSDK.Simulation,
    articulation: Articulation,
    joint_name: str,
    signals: Signals,
) -> JointGroup:

    cfg: ArticulationCfg = articulation.cfg
    plx_joints: tuple[str, ...] = cfg.plx_cfg.joint_to_plx_joints[joint_name]

    scene = articulation.openplx_result.scene()

    hinge_joints: list[Joint] = []
    prism_joints: list[Joint] = []

    for plx_joint_name in plx_joints:
        full_plx_joint_name = f"{cfg.plx_model_name}.{plx_joint_name}"

        constraint = find_agx_constraint_from(sim, plx_joint_name, scene)

        hinge = constraint.asHinge()  # type: ignore
        prism = constraint.asPrismatic()  # type: ignore
        joint_constraint = hinge or prism

        if joint_constraint is None:
            raise ValueError(f"joint {joint_name!r} has neither hinge or prismatic actuators")

        joint_scale = cfg.plx_cfg.joint_scale.get(plx_joint_name, 1.0)
        joint_offset = cfg.plx_cfg.joint_offset.get(plx_joint_name, 0.0)

        joint = build_joint(
            sim=sim,
            signals=signals,
            full_plx_joint_name=full_plx_joint_name,
            joint_constraint=joint_constraint,
            affine=Affine(scale=joint_scale, offset=joint_offset),
        )

        if hinge is not None:
            hinge_joints.append(joint)
        elif prism is not None:
            prism_joints.append(joint)

    return JointGroup(
        joint_name,
        prismatic_joints=prism_joints,
        hinge_joints=hinge_joints,
    )


def find_agx_constraint_from(
    sim: agxSDK.Simulation,
    joint_name: str,
    plx_scene,
    suffix: str = ".mate",
) -> agx.Constraint:
    plx_constraint_name = f"{joint_name}{suffix}"
    plx_obj = plx_scene.getObject(plx_constraint_name)

    if plx_obj is None:
        raise KeyError(f"No plx object found for {plx_constraint_name!r}")

    constraint_name = plx_obj.getName()
    constraint: agx.Constraint | None = sim.getConstraint(constraint_name)  # type: ignore

    if constraint is None:
        raise KeyError(f"No constraint with name {constraint_name!r} in simulation")

    return constraint


def build_joint(
    sim: agxSDK.Simulation,
    signals: Signals,
    full_plx_joint_name: str,
    joint_constraint: agx.Constraint1DOF,
    affine: Affine,
) -> Joint:
    actuator = find_actuator(sim, full_plx_joint_name)
    signal_alias = find_actuator_input_signal(signals, actuator) if actuator is not None else None
    range_controller = find_range(sim, full_plx_joint_name)

    return Joint(
        actuator=actuator,
        constraint=joint_constraint,
        signal_alias=signal_alias,
        range_controller=range_controller,
        affine=affine,
    )


def find_actuator(
    sim: agxSDK.Simulation,
    base_name: str,
    suffix: str = ".actuator",
) -> agx.Motor1D | None:
    act_name = f"{base_name}{suffix}"
    c1dof: agx.Constraint1DOF | None = sim.getConstraint1DOF(act_name)  # type: ignore

    if c1dof is None:
        logger.warning("No actuator with name %r in simulation", act_name)
        return None

    return c1dof.getMotor1D()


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


def find_actuator_input_signal(
    signals: Signals,
    actuator: agx.Motor1D,
    suffix: str = ".actuator",
) -> str | None:
    actuator_name: str = actuator.getName()

    for sig_string, sig in signals.inputs.items():
        sig_name = sig.getName()

        if "." not in sig_name:
            continue

        actuator_part, sig_suffix = sig_name.rsplit(".", 1)

        if sig_suffix.startswith("enable"):
            continue

        if actuator_name == actuator_part and actuator_part.endswith(suffix):
            return sig_string

    return None

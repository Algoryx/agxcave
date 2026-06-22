from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable
from openplx.Physics.Signals import Input, AngularVelocity1DInput, LinearVelocity1DInput, AngleInput, Force1DInput, Torque1DInput

from agxcave.agxenvs.control.joint import Joint
from agxcave.agxenvs.control.signals import Signals
from .controllers import (
    CommandMode,
    JointControllerBase,
    ImplicitJointControllerCfg,
    MimicJointControllerCfg,
)

if TYPE_CHECKING:
    from agxcave.agxenvs.assets import ArticulationCfg


@dataclass
class MimicSpec:
    cfg: MimicJointControllerCfg
    joint: Joint
    signal_alias: str


def build_controllers(
    joints: Iterable[Joint],
    signals: Signals,
    cfg: ArticulationCfg,
) -> dict[str, JointControllerBase]:
    controllers: dict[str, JointControllerBase] = {}
    mimic_specs: list[MimicSpec] = []

    for joint in joints:
        signal_alias = find_input_signal_from(signals, joint)
        if signal_alias is None:
            continue
        command_mode = resolve_command_mode(signals, signal_alias)

        controller_cfg = cfg.controllers.get(joint.name)
        if controller_cfg is None:
            controller_cfg = ImplicitJointControllerCfg(stiffness=None, damping=None)

        if isinstance(controller_cfg, MimicJointControllerCfg):
            mimic_specs.append(
                MimicSpec(
                    cfg=controller_cfg,
                    joint=joint,
                    signal_alias=signal_alias,
                )
            )
            continue

        controllers[joint.name] = controller_cfg.class_type(
            controller_cfg,
            joint,
            signal_alias,
            command_mode,
        )

    return _resolve_mimics(controllers, mimic_specs)


def _resolve_mimics(
    controllers: dict[str, JointControllerBase],
    mimic_specs: list[MimicSpec],
) -> dict[str, JointControllerBase]:
    for mimic_spec in mimic_specs:
        src_controller = controllers[mimic_spec.cfg.mimic]
        src_cfg_copy = src_controller.cfg.copy()  # type: ignore[reportAttributeAccessIssue]
        src_cfg_copy.control_sign = mimic_spec.cfg.control_sign

        controllers[mimic_spec.joint.name] = mimic_spec.cfg.class_type(
            src_cfg_copy,
            mimic_spec.joint,
            mimic_spec.signal_alias,
            src_controller,
        )

    return controllers


def resolve_command_mode(
    signals: Signals,
    signal_alias: str,
) -> CommandMode:
    signal_name = signals.inputs[signal_alias].getName().lower()
    if isinstance(signals.inputs[signal_alias], LinearVelocity1DInput) or isinstance(signals.inputs[signal_alias], AngularVelocity1DInput):
        return CommandMode.VELOCITY
    if isinstance(signals.inputs[signal_alias], AngleInput):
        return CommandMode.POSITION
    if isinstance(signals.inputs[signal_alias], Force1DInput) or isinstance(signals.inputs[signal_alias], Torque1DInput):
        return CommandMode.EFFORT
    raise ValueError(f"Unable to resolve command mode from signal {signal_name!r} with type {signals.inputs[signal_alias].getTypeList().pop()}.")


def find_input_signal_from(
    signals: Signals,
    joint: Joint,
) -> str | None:
    direct_alias = f"{joint.name}_input"
    if direct_alias in signals.inputs:
        return direct_alias

    actuator = joint.constraints.actuator
    if actuator is None:
        return None

    expected_tail = actuator.getName()

    for sig_string, sig in signals.inputs.items():
        sig_name = sig.getName()

        if "." not in sig_name:
            continue

        actuator_part, sig_suffix = sig_name.rsplit(".", 1)

        if sig_suffix.startswith("enable"):
            continue

        if actuator_part == expected_tail or actuator_part.endswith(f".{expected_tail}"):
            return sig_string

    raise ValueError(f"Actuator {actuator.getName()!r} without correspondiong signal alias")

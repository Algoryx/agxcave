from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable

import agx

from agxcave.agxenvs.control.joint import Joint
from agxcave.agxenvs.control.signals import Signals
from .controllers import (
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
        if joint.constraints.actuator is None:
            continue

        signal_alias = find_agx_actuator_input_from(
            signals,
            joint.constraints.actuator,
        )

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


def find_agx_actuator_input_from(
    signals: Signals,
    actuator: agx.Motor1D,
    suffixes: tuple[str, ...] = ("_actuator", ".actuator"),
) -> str:
    actuator_name: str = actuator.getName()

    for sig_string, sig in signals.inputs.items():
        sig_name = sig.getName()

        if "." not in sig_name:
            continue

        actuator_part, sig_suffix = sig_name.rsplit(".", 1)

        if sig_suffix.startswith("enable"):
            continue

        if actuator_name == actuator_part and any(actuator_part.endswith(sfx) for sfx in suffixes):
            return sig_string

    raise ValueError(f"Actuator {actuator.getName()!r} without corresponding signal alias")

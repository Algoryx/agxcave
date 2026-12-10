from __future__ import annotations

from typing import TYPE_CHECKING

from agxcave.agxenvs.control.joint import Joint
from .controller_base import JointControllerBase

if TYPE_CHECKING:
    from .controller_mimic_cfg import MimicJointControllerCfg


class MimicJointController(JointControllerBase):
    """Mirror another controller output with optional sign flip."""

    cfg: MimicJointControllerCfg

    def __init__(
        self,
        cfg: MimicJointControllerCfg,
        joint: Joint,
        signal_alias: str,
        source: JointControllerBase,
    ):
        super().__init__(cfg, joint, signal_alias, source.command_mode)
        self.source_controller = source

        self.joint.actuator_stiffness = source.joint.actuator_stiffness
        self.joint.actuator_attenuation = source.joint.actuator_attenuation
        if self.joint.has_motor_actuator:
            self.joint.actuator_locked_at_zero_speed = source.joint.actuator_locked_at_zero_speed

    def compute(self) -> float:
        return self.cfg.control_sign * self.source_controller.compute()

    def reset(self):
        if self.joint.has_motor_actuator:
            # Disable first to release the previously held position.
            self.joint.actuator_locked_at_zero_speed = False
            self.joint.actuator_locked_at_zero_speed = self.source_controller.joint.actuator_locked_at_zero_speed

    def set_target(
        self,
        *,
        position: float | None = None,
        velocity: float | None = None,
        effort: float | None = None,
    ) -> None:
        self.source_controller.set_target(
            position=position,
            velocity=velocity,
            effort=effort,
        )

from __future__ import annotations

from agxcave.agxenvs.control.joint import Joint
from agxcave.agxenvs.control.controllers.controller_base_cfg import JointControllerBaseCfg
from .controller_base import JointControllerBase


class MimicJointController(JointControllerBase):
    """Mirror another controller output with optional sign flip."""

    def __init__(
        self,
        cfg: JointControllerBaseCfg,
        joint: Joint,
        signal_alias: str,
        source: JointControllerBase,
    ):
        super().__init__(cfg, joint, signal_alias)
        self.source_controller = source
        self.joint.configure_actuator_gains(
            stiffness=self.cfg.stiffness,
            damping=self.cfg.damping,
        )

    def compute(self) -> float:
        return self.cfg.control_sign * self.source_controller.compute()

    def reset(self):
        pass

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

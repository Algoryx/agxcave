from __future__ import annotations

from typing import TYPE_CHECKING
from collections import deque
import random

from agxUtil import convertDampingCoefficientToSpookDamping

from agxcave.agxenvs.control.controllers.controller_base_cfg import JointControllerBaseCfg
from agxcave.agxenvs.control.joint import Joint
from .controller_base import JointControllerBase
from ..joint import JointState

if TYPE_CHECKING:
    from .controller_pd_cfg import (
        IdealPDJointControllerCfg,
        ImplicitJointControllerCfg,
        DelayedImplicitJointControllerCfg,
    )


class IdealPDJointController(JointControllerBase):
    """Ideal PD controller over joint state with optional feedforward effort."""

    cfg: IdealPDJointControllerCfg
    stiffness: float
    damping: float

    def __init__(self, cfg: JointControllerBaseCfg, joint: Joint, signal_alias: str):
        super().__init__(cfg, joint, signal_alias)
        self.stiffness = self._cfg.stiffness if self._cfg.stiffness is not None else 0.0
        self.damping = self._cfg.damping if self._cfg.damping is not None else 0.0

    def compute(self) -> float:
        state = self.joint.state
        target = self.target

        error_pos = 0.0
        if target.position is not None and state.position is not None:
            error_pos = target.position - state.position

        error_vel = 0.0
        if target.velocity is not None and state.velocity is not None:
            error_vel = target.velocity - state.velocity

        ff_effort = target.effort or 0.0

        return self.stiffness * error_pos + self.damping * error_vel + ff_effort

    def reset(self):
        pass


class ImplicitJointController(JointControllerBase):
    """Drive AGX actuator targets directly using position/velocity/effort inputs."""

    cfg: ImplicitJointControllerCfg

    def __init__(self, cfg: JointControllerBaseCfg, joint: Joint, signal_alias: str):
        super().__init__(cfg, joint, signal_alias)

        actuator = self.joint.constraints.actuator
        if actuator is None:
            raise ValueError(f"Missing actuator for joint {joint.name!r}")

        if self._cfg.stiffness is None:
            return
        actuator.setElasticity(self._cfg.stiffness)

        if self._cfg.damping is None:
            return
        actuator.setDamping(
            convertDampingCoefficientToSpookDamping(
                self._cfg.damping,  # type: ignore
                self._cfg.stiffness,  # type: ignore
            )
        )

    def compute(self) -> float:
        target = self.target

        if target.position is not None:
            return self.joint.affine.inv_map(target.position)
        if target.velocity is not None:
            return target.velocity * self.joint.control_sign
        if target.effort is not None:
            return target.effort * self.joint.control_sign

        raise ValueError("JointState has no position, velocity, or effort")

    def reset(self):
        pass


class DelayedImplicitJointController(ImplicitJointController):
    """Implicit controller that applies a randomized target delay in steps."""

    cfg: DelayedImplicitJointControllerCfg

    def __init__(
        self,
        cfg: DelayedImplicitJointControllerCfg,
        joint: Joint,
        signal_alias: str,
    ):
        super().__init__(cfg, joint, signal_alias)
        self._cfg = cfg

        self._delay_steps = 0
        self._target_history: deque[JointState] = deque(maxlen=self._cfg.max_delay + 1)
        self.reset()

    def reset(self) -> None:
        self._delay_steps = random.randint(self._cfg.min_delay, self._cfg.max_delay)
        self._target_history.clear()
        initial_target = JointState(
            position=self.target.position,
            velocity=self.target.velocity,
            effort=self.target.effort,
        )
        for _ in range(self._cfg.max_delay + 1):
            self._target_history.append(initial_target)

    def set_target(
        self,
        *,
        position: float | None = None,
        velocity: float | None = None,
        effort: float | None = None,
        replace: bool = True,
    ) -> None:
        super().set_target(position=position, velocity=velocity, effort=effort, replace=replace)
        self._target_history.append(
            JointState(
                position=self.target.position,
                velocity=self.target.velocity,
                effort=self.target.effort,
            )
        )

    def compute(self) -> float:
        delayed_target = self._target_history[-1 - self._delay_steps]

        if delayed_target.position is not None:
            return self.joint.affine.inv_map(delayed_target.position)

        if delayed_target.velocity is not None:
            return delayed_target.velocity * self.joint.control_sign

        if delayed_target.effort is not None:
            return delayed_target.effort * self.joint.control_sign

        raise ValueError("JointState has no position, velocity, or effort")

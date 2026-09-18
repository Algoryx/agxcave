from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING
from collections import deque
import random

from agxcave.agxenvs.control.controllers.controller_base_cfg import JointControllerBaseCfg
from agxcave.agxenvs.control.joint import Joint
from .controller_base import JointControllerBase
from ..joint import JointState

if TYPE_CHECKING:
    from .controller_base import CommandMode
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

    def __init__(self, cfg: JointControllerBaseCfg, joint: Joint, signal_alias: str, command_mode: CommandMode):
        super().__init__(cfg, joint, signal_alias, command_mode)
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

    def reset(self) -> None:
        self._target = JointState(position=self.joint.position, velocity=0.0, effort=0.0)


class ImplicitJointController(JointControllerBase):
    """Drive AGX actuator targets directly using position/velocity/effort inputs."""

    cfg: ImplicitJointControllerCfg

    def __init__(self, cfg: ImplicitJointControllerCfg, joint: Joint, signal_alias: str, command_mode: CommandMode):
        super().__init__(cfg, joint, signal_alias, command_mode)

        if cfg.velocity_limit is not None and cfg.velocity_limit <= 0.0:
            raise ValueError("velocity_limit must be positive when specified")
        if cfg.velocity_limit_stiffness is not None and cfg.velocity_limit_stiffness <= 0.0:
            raise ValueError("velocity_limit_stiffness must be positive when specified")

        if cfg.stiffness is not None:
            self.joint.actuator_stiffness = cfg.stiffness

        if cfg.damping is not None:
            self.joint.actuator_damping = cfg.damping

        if cfg.locked_at_zero_speed:
            self.joint.actuator_locked_at_zero_speed = True

        if (
            cfg.velocity_limit is not None
            and cfg.velocity_limit_stiffness is not None
            and not self.joint.has_motor_actuator
        ):
            self.joint.constraints.main.getMotor1D().setCompliance(1 / cfg.velocity_limit_stiffness)

    def _enforce_velocity_limit(self):
        if self.cfg.velocity_limit is None:
            return

        if abs(self.joint.velocity) >= self.cfg.velocity_limit:
            sign = 1 if self.joint.velocity >= 0.0 else -1
            target_speed = sign * self.cfg.velocity_limit / (self.joint.affine.scale * self.joint.control_sign)

            motor1D = self.joint.constraints.main.getMotor1D()
            motor1D.setEnable(True)
            motor1D.setSpeed(target_speed)
            return

        self.joint.constraints.main.getMotor1D().setEnable(False)
        return

    def _clip_to_velocity_limit(self):
        target = self._control_target()
        if self.cfg.velocity_limit is None or target.velocity is None:
            return
        if abs(target.velocity) >= self.cfg.velocity_limit:
            sign = 1 if target.velocity >= 0.0 else -1
            target.velocity = sign * self.cfg.velocity_limit

    def _control_target(self) -> JointState:
        return self.target

    def compute(self) -> float:
        target = self._control_target()

        if target.position is not None:
            self._enforce_velocity_limit()
            return self.joint.affine.inv_map(target.position)
        if target.velocity is not None:
            self._clip_to_velocity_limit()
            return target.velocity * self.joint.control_sign
        if target.effort is not None:
            self._enforce_velocity_limit()
            return target.effort * self.joint.control_sign

        raise ValueError("JointState has no position, velocity, or effort")


class DelayedImplicitJointController(ImplicitJointController):
    """Implicit controller that applies a randomized target delay in steps."""

    cfg: DelayedImplicitJointControllerCfg

    def __init__(
        self,
        cfg: DelayedImplicitJointControllerCfg,
        joint: Joint,
        signal_alias: str,
        command_mode: CommandMode,
    ):
        super().__init__(cfg, joint, signal_alias, command_mode)
        self._target_history: deque[JointState] = deque(maxlen=cfg.max_delay + 1)
        self._delay_steps = self._sample_delay_steps()
        self._seed_target_history()

    def reset(self) -> None:
        super().reset()
        self._delay_steps = self._sample_delay_steps()
        self._seed_target_history()

    def set_target(
        self,
        *,
        position: float | None = None,
        velocity: float | None = None,
        effort: float | None = None,
    ) -> None:
        super().set_target(position=position, velocity=velocity, effort=effort)
        self._target_history.append(replace(self.target))

    def _sample_delay_steps(self) -> int:
        return random.randint(self.cfg.min_delay, self.cfg.max_delay)

    def _seed_target_history(self) -> None:
        self._target_history.clear()
        initial_target = replace(self.target)
        for _ in range(self.cfg.max_delay + 1):
            self._target_history.append(initial_target)

    def _control_target(self) -> JointState:
        return self._target_history[-1 - self._delay_steps]

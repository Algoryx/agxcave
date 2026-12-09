from __future__ import annotations

import math
from collections import deque
from dataclasses import replace
from typing import TYPE_CHECKING, override

from agxPythonModules.agxRender.environment import simulation
from agxUtil import convertDampingCoefficientToAttenuation

from agxcave.agxenvs.control.controllers.controller_base_cfg import JointControllerBaseCfg
from agxcave.agxenvs.control.joint import Joint

from ..joint import JointState
from .controller_base import JointControllerBase

if TYPE_CHECKING:
    from .controller_base import CommandMode
    from .controller_pd_cfg import (
        DelayedImplicitJointControllerCfg,
        IdealPDJointControllerCfg,
        ImplicitJointControllerCfg,
    )


class IdealPDJointController(JointControllerBase):
    """Ideal PD controller over joint state with optional feedforward effort."""

    cfg: IdealPDJointControllerCfg
    stiffness: float
    damping: float

    def __init__(self, cfg: JointControllerBaseCfg, joint: Joint, signal_alias: str, command_mode: CommandMode):
        super().__init__(cfg, joint, signal_alias, command_mode)
        self.stiffness = self.cfg.stiffness if self.cfg.stiffness is not None else 0.0
        self.damping = self.cfg.damping if self.cfg.damping is not None else 0.0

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

        if cfg.stiffness is not None:
            self.joint.actuator_stiffness = cfg.stiffness

        if cfg.damping is not None:
            self.joint.actuator_attenuation = convertDampingCoefficientToAttenuation(
                cfg.damping, self.joint.actuator_stiffness, simulation().getTimeStep()
            )

        self._model_locked_at_zero_speed = self.joint.has_motor_actuator and self.joint.actuator_locked_at_zero_speed
        locked_at_zero_speed = cfg.locked_at_zero_speed
        if locked_at_zero_speed is not None and (self.joint.has_motor_actuator or locked_at_zero_speed):
            self.joint.actuator_locked_at_zero_speed = locked_at_zero_speed

        if (
            any(bound is not None for bound in cfg.velocity_limits)
            and cfg.velocity_limit_stiffness is not None
            and not self.joint.has_motor_actuator
        ):
            self.joint.constraints.main_motor.setCompliance(1 / cfg.velocity_limit_stiffness)

    def reset(self) -> None:
        super().reset()
        if self.joint.has_motor_actuator:
            locked_at_zero_speed = self.cfg.locked_at_zero_speed
            if locked_at_zero_speed is None:
                locked_at_zero_speed = self._model_locked_at_zero_speed
            # Disable first to release the previously held position.
            self.joint.actuator_locked_at_zero_speed = False
            self.joint.actuator_locked_at_zero_speed = locked_at_zero_speed

    def compute(self) -> float:
        target = self._effective_target

        if target.position is not None:
            self._enforce_velocity_limit()
            return self.joint.affine.inv_map_position(target.position)
        if target.velocity is not None:
            deadband_min, deadband_max = self.cfg.velocity_deadband
            velocity = 0.0 if deadband_min <= target.velocity <= deadband_max else target.velocity
            min_velocity, max_velocity = self.cfg.velocity_limits
            if min_velocity is not None:
                velocity = max(min_velocity, velocity)
            if max_velocity is not None:
                velocity = min(max_velocity, velocity)
            return self.joint.affine.inv_map_velocity(velocity) * self.joint.control_sign
        if target.effort is not None:
            self._enforce_velocity_limit()
            deadband_min, deadband_max = self.cfg.effort_deadband
            effort = 0.0 if deadband_min <= target.effort <= deadband_max else target.effort
            return effort * self.joint.control_sign

        raise ValueError("JointState has no position, velocity, or effort")

    @property
    def _effective_target(self) -> JointState:
        return self.target

    def _enforce_velocity_limit(self) -> None:
        min_velocity, max_velocity = self.cfg.velocity_limits
        if min_velocity is None and max_velocity is None:
            return

        motor = self.joint.constraints.main_motor
        velocity = self.joint.velocity
        if min_velocity is not None and velocity <= min_velocity:
            velocity_limit = min_velocity
            corrective_direction = 1.0
        elif max_velocity is not None and velocity >= max_velocity:
            velocity_limit = max_velocity
            corrective_direction = -1.0
        else:
            motor.setEnable(False)
            return

        target_velocity = self.joint.affine.inv_map_velocity(velocity_limit) * self.joint.control_sign
        native_corrective_direction = corrective_direction * self.joint.affine.sign * self.joint.control_sign
        force_range = (0.0, math.inf) if native_corrective_direction > 0.0 else (-math.inf, 0.0)

        motor.setSpeed(target_velocity)
        motor.setForceRange(*force_range)
        motor.setEnable(True)


class DelayedImplicitJointController(ImplicitJointController):
    """Implicit controller that applies a fixed target delay in simulation seconds."""

    cfg: DelayedImplicitJointControllerCfg

    def __init__(
        self,
        cfg: DelayedImplicitJointControllerCfg,
        joint: Joint,
        signal_alias: str,
        command_mode: CommandMode,
    ):
        super().__init__(cfg, joint, signal_alias, command_mode)
        self._pending_targets: deque[tuple[float, JointState]] = deque()
        """Pending joint targets in submission order.

        Stored along with the simulation time when the target should be
        activated.
        """
        self._delayed_target: JointState = replace(self.target)
        """Most recently activated target, or the initial/reset target."""

    def reset(self) -> None:
        super().reset()
        self._pending_targets.clear()
        self._delayed_target = replace(self.target)

    def set_target(
        self,
        *,
        position: float | None = None,
        velocity: float | None = None,
        effort: float | None = None,
    ) -> None:
        super().set_target(position=position, velocity=velocity, effort=effort)
        self._pending_targets.append((simulation().getTimeStamp() + self.cfg.delay, replace(self.target)))

    def compute(self) -> float:
        time = simulation().getTimeStamp()
        while self._pending_targets and self._pending_targets[0][0] <= time + 1e-12:
            _, self._delayed_target = self._pending_targets.popleft()
        return super().compute()

    @override
    def on_simulation_time_changed(self, time_shift: float) -> None:
        """Shift all pending target deadlines."""
        self._pending_targets = deque((deadline + time_shift, target) for deadline, target in self._pending_targets)

    @property
    def _effective_target(self) -> JointState:
        return self._delayed_target

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto

import agx
from agxPythonModules.agxRender.environment import simulation
from agxUtil import (
    convertAttenuationToDampingCoefficient,
    convertDampingCoefficientToAttenuation,
)


AGXActuator = agx.Motor1D | agx.LockController


@dataclass
class Affine:
    """Convert native joint coordinates to interface coordinates and back."""

    scale: float = 1.0
    offset: float = 0.0

    @property
    def sign(self) -> float:
        return 1.0 if self.scale >= 0.0 else -1.0

    def map_position(self, sim_value: float) -> float:
        return self.scale * sim_value + self.offset

    def inv_map_position(self, real_value: float) -> float:
        return (real_value - self.offset) / self.scale

    def map_velocity(self, sim_value: float) -> float:
        return self.scale * sim_value

    def inv_map_velocity(self, real_value: float) -> float:
        return real_value / self.scale


class JointType(Enum):
    HINGE = auto()
    PRISMATIC = auto()


@dataclass
class JointState:
    position: float | None = None
    velocity: float | None = None
    effort: float | None = None


@dataclass
class AGXConstraints:
    main: agx.Constraint1DOF
    actuator: AGXActuator | None
    range: agx.RangeController | None

    @property
    def main_motor(self) -> agx.Motor1D:
        return self.main.getMotor1D()

    @property
    def main_lock(self) -> agx.LockController:
        return self.main.getLock1D()


@dataclass
class Joint:
    name: str
    group_name: str
    kind: JointType
    constraints: AGXConstraints
    affine: Affine = field(default_factory=Affine)
    control_sign: float = 1.0

    @property
    def position(self) -> float:
        return self.affine.map_position(self.constraints.main.getAngle())

    @property
    def velocity(self) -> float:
        return self.affine.map_velocity(self.constraints.main.getCurrentSpeed()) * self.control_sign

    @property
    def actuator(self) -> AGXActuator:
        actuator = self.constraints.actuator
        if actuator is None:
            raise RuntimeError(f"Joint {self.name!r} has no actuator")
        return actuator

    @property
    def motor_actuator(self) -> agx.Motor1D:
        actuator = self.actuator
        if not isinstance(actuator, agx.Motor1D):
            raise RuntimeError(f"Joint {self.name!r} actuator is not a Motor1D")
        return actuator

    @property
    def has_motor_actuator(self) -> bool:
        return isinstance(self.constraints.actuator, agx.Motor1D)

    @property
    def effort(self) -> float:
        return self.actuator.getCurrentForce() * self.affine.sign

    @property
    def state(self) -> JointState:
        return JointState(
            self.position,
            self.velocity,
            self.effort if self.constraints.actuator else None,
        )

    @property
    def range_limit(self) -> tuple[float, float]:
        if self.constraints.range is None:
            return (-float("inf"), float("inf"))
        rng: agx.RangeReal = self.constraints.range.getRange()
        lo = self.affine.map_position(rng.lower())
        hi = self.affine.map_position(rng.upper())
        return (min(lo, hi), max(lo, hi))

    @range_limit.setter
    def range_limit(self, new_range: tuple[float, float]) -> None:
        if self.constraints.range is None:
            raise RuntimeError("Cannot set range limit on joint w/o RangeController")
        lo, hi = map(self.affine.inv_map_position, new_range)
        mapped_range = (min(lo, hi), max(lo, hi))
        self.constraints.range.setRange(*mapped_range)

    @property
    def effort_limit(self) -> tuple[float, float]:
        fr: agx.RangeReal = self.actuator.getForceRange()
        lo = self.affine.sign * fr.lower()
        hi = self.affine.sign * fr.upper()
        return (min(lo, hi), max(lo, hi))

    @effort_limit.setter
    def effort_limit(self, new_limit: tuple[float, float]) -> None:
        lo, hi = map(lambda x: x * self.affine.sign, new_limit)
        mapped_limit = (min(lo, hi), max(lo, hi))
        self.actuator.setForceRange(*mapped_limit)

    @property
    def actuator_stiffness(self) -> float:
        return self.actuator.getStiffness()

    @property
    def actuator_damping(self) -> float:
        attenuation = self.actuator.getAttenuation()
        return convertAttenuationToDampingCoefficient(attenuation, self.actuator_stiffness, simulation().getTimeStep())

    @actuator_stiffness.setter
    def actuator_stiffness(
        self,
        stiffness: float,
    ) -> None:
        self.actuator.setStiffness(stiffness)

    @actuator_damping.setter
    def actuator_damping(
        self,
        damping: float,
    ) -> None:
        attenuation = convertDampingCoefficientToAttenuation(
            damping, self.actuator_stiffness, simulation().getTimeStep()
        )
        self.actuator.setAttenuation(attenuation)

    @property
    def actuator_locked_at_zero_speed(self) -> bool:
        return self.motor_actuator.getLockedAtZeroSpeed()

    @actuator_locked_at_zero_speed.setter
    def actuator_locked_at_zero_speed(self, enable: bool) -> None:
        self.motor_actuator.setLockedAtZeroSpeed(enable)

    def enable_lock(self, enable: bool):
        self.constraints.main_lock.setEnable(enable)

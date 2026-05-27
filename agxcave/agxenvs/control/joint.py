from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto

import agx
from agxUtil import convertDampingCoefficientToSpookDamping


AGXActuator = agx.Motor1D | agx.LockController


@dataclass
class Affine:
    scale: float = 1.0
    offset: float = 0.0

    @property
    def sign(self) -> float:
        return 1.0 if self.scale >= 0.0 else -1.0

    def map(self, sim_value: float) -> float:
        return self.scale * sim_value + self.offset

    def inv_map(self, real_value: float) -> float:
        return (real_value - self.offset) / self.scale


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
    lock: agx.LockController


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
        return float(self.affine.map(self.constraints.main.getAngle()))

    @property
    def velocity(self) -> float:
        return float(self.constraints.main.getCurrentSpeed() * self.affine.scale * self.control_sign)

    @property
    def effort(self) -> float:
        if self.constraints.actuator is None:
            raise RuntimeError("Cannot compute effort on unactuated joint")
        return float(self.constraints.actuator.getCurrentForce() * self.affine.sign)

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
        lo = self.affine.map(rng.lower())
        hi = self.affine.map(rng.upper())
        return (min(lo, hi), max(lo, hi))

    @range_limit.setter
    def range_limit(self, new_range: tuple[float, float]) -> None:
        if self.constraints.range is None:
            raise RuntimeError("Cannot set range limit on joint w/o RangeController")
        lo, hi = map(self.affine.inv_map, new_range)
        mapped_range = (min(lo, hi), max(lo, hi))
        self.constraints.range.setRange(*mapped_range)

    @property
    def effort_limit(self) -> tuple[float, float]:
        if self.constraints.actuator is None:
            raise ValueError(f"Unable to compute effort of unactuated joint: {self.name}")
        fr: agx.RangeReal = self.constraints.actuator.getForceRange()
        lo = self.affine.sign * fr.lower()
        hi = self.affine.sign * fr.upper()
        return (min(lo, hi), max(lo, hi))

    @effort_limit.setter
    def effort_limit(self, new_limit: tuple[float, float]) -> None:
        if self.constraints.actuator is None:
            raise RuntimeError("Cannot set effort limit on unactuated joint")
        lo, hi = map(lambda x: x * self.affine.sign, new_limit)
        mapped_limit = (min(lo, hi), max(lo, hi))
        self.constraints.actuator.setForceRange(*mapped_limit)

    def configure_actuator_gains(
        self,
        stiffness: float | None = None,
        damping: float | None = None,
    ) -> None:
        actuator = self.constraints.actuator
        if actuator is None:
            raise ValueError(f"Missing actuator for joint {self.name!r}")

        if stiffness is None:
            return

        actuator.setElasticity(stiffness)

        if damping is None:
            return

        actuator.setDamping(convertDampingCoefficientToSpookDamping(damping, stiffness))  # type: ignore

    def enable_lock(self, enable: bool):
        self.constraints.lock.setEnable(enable)

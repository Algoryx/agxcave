from typing import Protocol, cast, Literal
from collections.abc import Iterator
from dataclasses import dataclass

import agx


@dataclass
class Joint:
    actuator: agx.Motor1D | None
    constraint: agx.Constraint1DOF
    sign: int
    signal_alias: str | None
    range_controller: agx.RangeController | None

    @property
    def position(self) -> float:
        return float(self.constraint.getAngle() * self.sign)

    @property
    def velocity(self) -> float:
        return float(self.constraint.getCurrentSpeed() * self.sign)

    @property
    def effort(self) -> float:
        if self.actuator is None:
            raise RuntimeError("Cannot compute effort on unactuated joint")
        return float(self.actuator.getCurrentForce() * self.sign)

    @property
    def range_limit(self) -> tuple[float, float]:
        if self.range_controller is None:
            return (-float("inf"), float("inf"))
        rng: agx.RangeReal = self.range_controller.getRange()
        return (rng.lower(), rng.upper())

    @range_limit.setter
    def range_limit(self, new_range: tuple[float, float]) -> None:
        if self.range_controller is None:
            raise RuntimeError("Cannot set range limit on joint w/o RangeController")
        self.range_controller.setRange(*new_range)

    @property
    def effort_limit(self) -> tuple[float, float] | None:
        if self.actuator is None:
            return None
        fr: agx.RangeReal = self.actuator.getForceRange()
        return (fr.lower(), fr.upper())

    @effort_limit.setter
    def effort_limit(self, new_limit: tuple[float, float]) -> None:
        if self.actuator is None:
            raise RuntimeError("Cannot set effort limit on unactuated joint")
        self.actuator.setForceRange(*new_limit)


class ActuatedJoint(Protocol):
    actuator: agx.Motor1D
    constraint: agx.Constraint1DOF
    sign: int
    signal_alias: str
    range_limit: tuple[float, float]
    effort: float
    effort_limit: tuple[float, float]


@dataclass
class JointGroup:
    name: str
    prismatic_joints: list[Joint]
    hinge_joints: list[Joint]

    @property
    def joints(self) -> list[Joint]:
        return self.prismatic_joints + self.hinge_joints

    @property
    def actuated_joints(self) -> list[ActuatedJoint]:
        return [
            cast(ActuatedJoint, j)
            for j in self.joints
            if j.actuator is not None and j.signal_alias is not None
        ]

    def joint_position(self, prefer: Literal["hinge", "prismatic"]) -> float:
        joints = self._select_joints(prefer)
        return sum(j.position for j in joints) / len(joints)

    def joint_velocity(self, prefer: Literal["hinge", "prismatic"]) -> float:
        joints = self._select_joints(prefer)
        return sum(j.velocity for j in joints) / len(joints)

    def joint_effort(self) -> float:
        joints = self.actuated_joints
        return sum(j.effort for j in joints) / len(joints)

    def joint_range_limit(self, prefer: Literal["hinge", "prismatic"]) -> tuple[float, float]:
        joints = self._select_joints(prefer)
        lo = min(j.range_limit[0] for j in joints)
        hi = max(j.range_limit[1] for j in joints)
        return (lo, hi)

    @property
    def joint_effort_limit(self) -> tuple[float, float]:
        limits = [j.effort_limit for j in self.actuated_joints]
        lo = min(l[0] for l in limits)
        hi = max(l[1] for l in limits)
        return (lo, hi)

    @joint_effort_limit.setter
    def joint_effort_limit(self, new_limit: tuple[float, float]) -> None:
        for j in self.actuated_joints:
            j.effort_limit = new_limit

    def _select_joints(self, prefer: Literal["hinge", "prismatic"]) -> list[Joint]:
        if prefer == "hinge":
            joints = self.hinge_joints or self.prismatic_joints
        elif prefer == "prismatic":
            joints = self.prismatic_joints or self.hinge_joints
        else:
            raise ValueError(f"Invalid joint preference {prefer!r}")

        if not joints:
            raise RuntimeError(f"JointGroup {self.name!r} has no joints to compute from")

        return joints

    def __iter__(self) -> Iterator[Joint]:
        return iter(self.joints)

    def __len__(self) -> int:
        return len(self.joints)

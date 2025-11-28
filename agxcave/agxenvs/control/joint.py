from typing import Protocol, cast
from collections.abc import Iterator
from dataclasses import dataclass

import agx


@dataclass
class Joint:
    actuator: agx.Motor1D | None
    constraint: agx.Constraint
    sign: int
    signal_alias: str | None
    range_limit: tuple[float, float]


class ActuatedJoint(Protocol):
    actuator: agx.Motor1D
    constraint: agx.Constraint
    sign: int
    signal_alias: str | None
    range_limit: tuple[float, float]


class JointWithSignal(Protocol):
    actuator: agx.Motor1D
    constraint: agx.Constraint
    sign: int
    signal_alias: str
    range_limit: tuple[float, float]


@dataclass
class JointGroup:
    name: str
    prismatic_joints: list[Joint]
    hinge_joints: list[Joint]

    @property
    def joints(self) -> list[Joint]:
        return self.prismatic_joints + self.hinge_joints

    @property
    def active_joints(self) -> list[JointWithSignal]:
        return [cast(JointWithSignal, j) for j in self.joints if j.signal_alias is not None]

    @property
    def actuated_joints(self) -> list[ActuatedJoint]:
        return [cast(ActuatedJoint, j) for j in self.joints if j.actuator is not None]

    @property
    def range_limit(self) -> tuple[float, float]:
        """Return the joint range as the union of all active joint ranges."""
        active = self.active_joints
        lo = min(a.range_limit[0] for a in active)
        hi = max(a.range_limit[1] for a in active)
        return (lo, hi)

    def __iter__(self) -> Iterator[Joint]:
        return iter(self.joints)

    def __len__(self) -> int:
        return len(self.joints)

    def __str__(self) -> str:
        lo, hi = self.range_limit
        return (
            f"JointGroup(name={self.name!r}, "
            f"range=({lo: .3g}, {hi: .3g}), "
            f"joints={len(self.joints)}, "
            f"active/actuated={len(self.active_joints)})"
        )

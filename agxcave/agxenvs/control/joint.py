from typing import Protocol, cast,  Literal
from collections.abc import Iterator
from dataclasses import dataclass

import agx


@dataclass
class Joint:
    actuator: agx.Motor1D | None
    constraint: agx.Constraint1DOF
    sign: int
    signal_alias: str | None
    range_limit: tuple[float, float]


class ActuatedJoint(Protocol):
    actuator: agx.Motor1D
    constraint: agx.Constraint1DOF
    sign: int
    signal_alias: str | None
    range_limit: tuple[float, float]


class JointWithSignal(Protocol):
    actuator: agx.Motor1D
    constraint: agx.Constraint1DOF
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

    def joint_position(self, prefer: Literal["hinge", "prismatic"]) -> float:
        joints = self._select_joints(prefer)
        return sum(j.constraint.getAngle() * j.sign for j in joints) / len(joints)

    def joint_velocity(self, prefer: Literal["hinge", "prismatic"]) -> float:
        joints = self._select_joints(prefer)
        return sum(j.constraint.getCurrentSpeed() * j.sign for j in joints) / len(joints)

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

    def __str__(self) -> str:
        lo, hi = self.range_limit
        return (
            f"JointGroup(name={self.name!r}, "
            f"range=({lo: .3g}, {hi: .3g}), "
            f"joints={len(self.joints)}, "
            f"active/actuated={len(self.active_joints)})"
        )

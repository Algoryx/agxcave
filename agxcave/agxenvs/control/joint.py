from dataclasses import dataclass

import agx


@dataclass
class Actuator:
    motor: agx.Motor1D
    constraint: agx.Constraint
    direction: int
    plx_signal_name: str | None
    range_limit: tuple[float, float]

@dataclass
class ActuatedJoint:
    name: str
    prismatic_actuators: list[Actuator]
    hinge_actuators: list[Actuator]

    @property
    def actuators(self) -> list[Actuator]:
        return self.prismatic_actuators + self.hinge_actuators

    @property
    def active_actuators(self) -> list[Actuator]:
        return [a for a in self.actuators if a.plx_signal_name is not None]

    @property
    def range_limit(self) -> tuple[float, float]:
        """Return the joint range as the union of all active actuator ranges."""
        active = self.active_actuators
        lo = min(a.range_limit[0] for a in active)
        hi = max(a.range_limit[1] for a in active)
        return (lo, hi)

    def __str__(self) -> str:
        lo, hi = self.range_limit
        return (
            f"ActuatedJoint(name={self.name!r}, "
            f"range=({lo: .3g}, {hi: .3g}), "
            f"actuators={len(self.actuators)}, "
            f"active={len(self.active_actuators)})"
        )


@dataclass
class ActuatedJoint2:  # TODO fix name
    actuator: agx.Motor1D
    constraint: agx.Constraint
    sign: int
    signal_alias: str | None
    range_limit: tuple[float, float]


@dataclass
class JointGroup:
    name: str
    prismatic_joints: list[ActuatedJoint2]
    hinge_joints: list[ActuatedJoint2]

    @property
    def joints(self) -> list[ActuatedJoint2]:
        return self.prismatic_joints + self.hinge_joints

    @property
    def active_joints(self) -> list[ActuatedJoint2]:
        return [a for a in self.joints if a.signal_alias is not None]

    @property
    def range_limit(self) -> tuple[float, float]:
        """Return the joint range as the union of all active actuator ranges."""
        active = self.active_joints
        lo = min(a.range_limit[0] for a in active)
        hi = max(a.range_limit[1] for a in active)
        return (lo, hi)

    def __str__(self) -> str:
        lo, hi = self.range_limit
        return (
            f"ActuatedJoint(name={self.name!r}, "
            f"range=({lo: .3g}, {hi: .3g}), "
            f"actuators={len(self.joints)}, "
            f"active={len(self.active_joints)})"
        )

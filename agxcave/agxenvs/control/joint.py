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
        active = self.active_actuators

        lo, hi = active[0].range_limit
        for a in active[1:]:
            l, h = a.range_limit
            lo = min(lo, l)
            hi = max(hi, h)
        return (lo, hi)

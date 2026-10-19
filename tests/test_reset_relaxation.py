from typing import cast

import agx

from agxcave.agxenvs.relaxation_cfg import RelaxedBodyCfg
from agxcave.agxenvs.relaxation import velocity_status_for_bodies


class Vec:
    def __init__(self, x: float, y: float, z: float):
        self._x = x
        self._y = y
        self._z = z

    def length(self):
        return (self._x * self._x + self._y * self._y + self._z * self._z) ** 0.5


class Body:
    def __init__(self, linear: Vec, angular: Vec):
        self._linear = linear
        self._angular = angular

    def getVelocity(self):
        return self._linear

    def getAngularVelocity(self):
        return self._angular


def test_velocity_status_for_bodies_reports_threshold_failures():
    bodies = {
        "base": Body(Vec(0.01, 0.0, 0.0), Vec(0.02, 0.0, 0.0)),
        "tool": Body(Vec(0.2, 0.0, 0.0), Vec(0.0, 0.0, 0.0)),
    }

    status = velocity_status_for_bodies(
        name="robot",
        body_cfgs=(
            RelaxedBodyCfg(body="base", max_linear_velocity=0.05, max_angular_velocity=0.05),
            RelaxedBodyCfg(body="tool", max_linear_velocity=0.05, max_angular_velocity=0.05),
        ),
        bodies=cast(tuple[agx.RigidBody, ...], (bodies["base"], bodies["tool"])),
    )

    assert status.relaxed is False
    assert status.reason == "velocity thresholds exceeded: tool.linear_velocity"
    assert status.metrics == {
        "base.angular_velocity": 0.02,
        "base.linear_velocity": 0.01,
        "tool.angular_velocity": 0.0,
        "tool.linear_velocity": 0.2,
    }

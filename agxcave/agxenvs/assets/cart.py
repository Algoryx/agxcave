# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from __future__ import annotations

import numpy as np
import agx, agxCollide
from agxcave.agxenvs.assets.articulation import Articulation

class Cart(Articulation):
    def __init__(self, cfg, sim=None):
        # 1) let the base class store cfg/sim, init bodies/joints and call _initialize_impl
        super().__init__(cfg, sim)

    def _initialize_impl(self):
        # -- 1) create the rigid body
        geom = agxCollide.Geometry(agxCollide.Box(agx.Vec3(self.cfg.size)))
        body = agx.RigidBody(geom)
        z = float(np.random.uniform(*self.cfg.z_range))
        body.setPosition(self.cfg.x, self.cfg.y, z)
        self.sim.add(body)
        self._register_body("cart", body)

        # -- 2) prismatic joint
        track = agx.Prismatic(agx.Vec3(*self.cfg.axis), body)
        rng   = track.getRange1D()
        rng.setEnable(True)
        rng.setRange(agx.RangeReal(*self.cfg.track_range))
        self.sim.add(track)
        self._register_joint("track", track)

        # -- 3) motor
        m = track.getMotor1D()
        m.setEnable(True)
        m.setSpeed(self.cfg.speed)
        m.setForceRange(-self.cfg.force, self.cfg.force)
        self.motor = m

    def reset(self):
        # respawn at new z, reset joint
        body = self.bodies["cart"]
        z = float(np.random.uniform(*self.cfg.z_range))
        body.setPosition(self.cfg.x, self.cfg.y, z)
        # Reset the prismatic joint range to its min
        r = self.joints["track"].getRange1D()
        r.setRange(agx.RangeReal(*self.cfg.track_range))

        # -- convenience accessors --

    def get_position(self) -> agx.Vec3:
        return self.bodies["cart"].getPosition()

    def set_position(self, pos: agx.Vec3):
        self.bodies["cart"].setPosition(pos)

    #def get_joint_position(self) -> float:
    #    return self.joints["track"].getRange1D().getPosition()
#
    #def set_joint_position(self, p: float):
    #    self.joints["track"].getRange1D().setPosition(p)

    def get_speed(self) -> float:
        return self.motor.getSpeed()

    def set_speed(self, s: float):
        self.motor.setSpeed(s)

    def get_track_angle(self):
        return self.joints["track"].getAngle()
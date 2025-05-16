from dataclasses import dataclass, field
from typing import Tuple
import numpy as np
import agx, agxCollide, agxUtil



class Cart:
    """
    Cart entity: 
      • body   → agx.RigidBody 
      • track  → agx.Prismatic joint 
      • motor  → agx.Prismatic motor 
    """
    # def __init__(self, sim: agxSDK.Simulation, cfg: CartCfg):
    def __init__(self, sim, cfg):
        self.sim = sim
        self.cfg = cfg

        # 1) create the rigid‐body (box)
        geom = agxCollide.Geometry(agxCollide.Box(agx.Vec3(cfg.size)))
        body = agx.RigidBody(geom)

        # 2) randomize Z, position it
        z = float(np.random.uniform(*cfg.z_range))
        body.setPosition(cfg.x, cfg.y, z)
        sim.add(body)
        self.body = body

        # 3) prismatic joint along cfg.axis
        axis_vec = agx.Vec3(*cfg.axis)
        track = agx.Prismatic(axis_vec, body)
        rng = track.getRange1D()
        rng.setEnable(True)
        rng.setRange(agx.RangeReal(*cfg.track_range))

        # 4) motor on that prismatic
        motor = track.getMotor1D()
        motor.setEnable(True)
        motor.setSpeed(cfg.speed)
        motor.setForceRange(-cfg.force, cfg.force)

        sim.add(track)
        self.track = track
        self.motor = motor

    def reset(self):
        """Re‐sample Z and teleport the cart back to start."""
        z = float(np.random.uniform(*self.cfg.z_range))
        self.body.setPosition(self.cfg.x, self.cfg.y, z)
        # reset the joint position too:
        # we have to write back into PhysX, so we do a cleanup+init or direct API:
        self.track.getRange1D().getMin()  
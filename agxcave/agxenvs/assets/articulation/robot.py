# AGX Dynamics imports
import agx
import agxPowerLine
import agxDriveTrain
import agxCollide
import agxUtil
from agxPythonModules.robots.generic_robot import GenericRobot

class ActuatedRobot(GenericRobot):
    def __init__(self, sim, cfg):
        # 1) build the bodies & hinges
        super().__init__(sim, create_visual=cfg.create_visual)

        # 2) optional gravity off
        if cfg.disable_gravity:
            for body in self.bodies:
                body.setEnableGravity(False)

        # 3) set initial pose
        for name, pos in cfg.init_joint_pos.items():
            self.hinges[name].setAngle(pos)

        # 4) enable all hinge motors zero-speed locked
        for hinge in self.hinges:
            m = hinge.getMotor1D()
            m.setEnable(True)
            m.setLockedAtZeroSpeed(True)
            m.setSpeed(0)

        # 5) build the drivetrain
        self._build(sim, cfg)
        
        # 6) now build & weld the tool if config provided
        if cfg.tool_cfg:
            self._build_tool(sim, cfg.tool_cfg)

    def apply_torques(self, torques):
        """Send a list/array of torques to the two action joints."""
        for (hinge, lookup), tau in zip(self.joints, torques):
            lookup.clear()
            lookup.insertValue(0, float(tau))

    def get_angles(self):
        """Get current angles of the action joints."""
        return [hinge.getAngle() for hinge in self.action_hinges]
    
    # helpers
    def _build(self, sim, cfg):
        self.powerline = agxPowerLine.PowerLine()
        sim.add(self.powerline)

        self.action_hinges = []
        self.joints        = []

        for i, hinge_name in enumerate(cfg.action_hinge_names):
            hinge = self.hinges[hinge_name]
            self.action_hinges.append(hinge)

            # disable AGX motor
            hinge.getMotor1D().setEnable(False)

            # engine + lookup
            engine = agxDriveTrain.Engine()
            engine.setPowerGenerator(agxPowerLine.TorqueGenerator(engine.getRotationalDimension()))
            lookup = engine.getPowerGenerator().getPowerTimeIntegralLookupTable()
            engine.setThrottle(1.0)
            engine.setInertia(self.motor_inertia[i])
            self.powerline.add(engine)

            # gear + actuator
            gear = agxDriveTrain.HolonomicGear()
            gear.setGearRatio(cfg.gear_ratio[i])
            actuator = agxPowerLine.RotationalActuator(hinge)

            engine.connect(gear)
            gear.connect(actuator)

            self.joints.append((hinge, lookup))

    def _build_tool(self, sim, tcfg):
        # 1) create geometry
        if tcfg.shape == "sphere":
            geom = agxCollide.Geometry(agxCollide.Sphere(tcfg.radius))
        else:
            geom = agxCollide.Geometry(agxCollide.Box(agx.Vec3(*tcfg.size)))

        # 2) make the rigid body
        rb = agx.RigidBody(geom)
        rb.setPosition(*tcfg.init_position)
        sim.add(rb)

        # 3) optional collision disabling
        for link in (tcfg.disable_collisions_with or []):
            agxUtil.setEnableCollisions(self.bodies[link], rb, False)

        # 4) weld it to the chosen parent link
        parent = self.bodies[tcfg.parent_link]
        f1, f2 = agx.Frame(), agx.Frame()
        agx.Constraint.calculateFramesFromWorld(
            rb.getPosition(), agx.Vec3.X_AXIS(),
            rb, f1, parent, f2
        )
        sim.add(agx.LockJoint(rb, f1, parent, f2))

        # 5) store for easy access
        self.tool = rb

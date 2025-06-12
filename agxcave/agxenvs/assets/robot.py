# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from __future__ import annotations

from typing import TYPE_CHECKING

import agx, agxCollide, agxUtil, agxOSG
import agxPowerLine, agxDriveTrain
from agxPythonModules.agxGym.envs.models.model_utils import (
    reset_bodies,
    reset_constraints,
)

from agxcave.agxenvs.assets.articulation import Articulation

if TYPE_CHECKING:
    from agxcave.agxenvs.assets.robot_cfg import GenericRobotCfg

gray   = agx.Vec4f(0.20, 0.20, 0.20, 1)
orange = agx.Vec4f(0.89, 0.43, 0.15, 1)


class GenericRobot(Articulation):
    """
    A multi-body articulated robot with power-line drivetrain
    built into its two action hinges.
    """
    cfg: GenericRobotCfg

    def __init__(self, cfg: GenericRobotCfg, sim=None):
        # Articulation.__init__ will call _initialize_impl() then _create_visual()
        super().__init__(cfg, sim)

    def _initialize_impl(self):
        sim = self.sim
        cfg = self.cfg

        # disable self-collision
        group = sim.getSpace().getUniqueGroupID()
        sim.getSpace().setEnablePair(group, group, False)

        # 1) load all links & register them
        link_specs = [
            ("plate",        "bottom_plate",   gray),
            ("bottom",       "bottom",         orange),
            ("middle",       "middle",         orange),
            ("top",          "top",            orange),
            ("neck",         "head_attachment",orange),
            ("head",         "head",           gray),
            ("headPlate",    "head_plate",     gray),
        ]
        for body_name, mesh_name, color in link_specs:
            filename = f"data/models/robots/Generic/{mesh_name}.obj"
            rb = agx.RigidBody(filename)
            mesh = agxUtil.createTrimesh(filename,
                                         agxCollide.Trimesh.NO_WARNINGS,
                                         agx.Matrix3x3(),
                                         agx.Vec3())
            rd   = agxUtil.createRenderData(filename,
                                            agx.Matrix3x3(),
                                            agx.Vec3())
            mesh.setRenderData(rd)
            mat = agxCollide.RenderMaterial()
            mat.setDiffuseColor(color)
            rd.setRenderMaterial(mat)
            geom = agxCollide.Geometry(mesh)
            rb.add(geom)
            sim.add(rb)
            agxUtil.addGroup(rb, group)
            self._register_body(body_name, rb)

        # 2) connect hinges & register
        hinge_specs = [
            ("bottom",        "plate",     "bottom",       (0,0,0.169),    (0,0,1),      None),
            ("bottomMiddle",  "bottom",    "middle",       (0.429,0,0.860),(0,1,0),      agx.RangeReal(-3.05,0.32)),
            ("middleTop",     "middle",    "top",          (0.057,0,1.801),(0,1,0),      agx.RangeReal(3.52,-0.04)),
            ("topHead",       "top",       "neck",         (0.906,0.083,1.801),(1,0,0),   None),
            ("head",          "neck",      "head",         (1.134,0,1.801),(0,1,0),      agx.RangeReal(2.12,-2.12)),
            ("headPlate",     "head",      "headPlate",    (1.32,0.085,1.801),(1,0,0),   None),
        ]
        for name, parent, child, pos, axis, rng in hinge_specs:
            f1, f2 = agx.Frame(), agx.Frame()
            agx.Constraint.calculateFramesFromWorld(
                agx.Vec3(*pos),
                agx.Vec3(*axis),
                self.bodies[parent],
                f1,
                self.bodies[child],
                f2
            )
            hinge = agx.Hinge(self.bodies[parent], f1,
                              self.bodies[child],   f2)
            if rng is not None:
                hinge.getRange1D().setEnable(True)
                hinge.getRange1D().setRange(rng)
            sim.add(hinge)
            self._register_joint(name, hinge)

        # 3) configure all motors at zero‐speed lock
        for name in cfg.joint_names:
            m = self.joints[name].getMotor1D()
            m.setEnable(True)
            m.setLockedAtZeroSpeed(True)
            m.setSpeed(0.0)

        # 4) install power-line → engine → gear → actuator on the action hinges
        pl = agxPowerLine.PowerLine()
        sim.add(pl)
        
        # store (hinge, lookupTable) pairs for torque control
        self.actuators = []
        for i, name in enumerate(cfg.action_joints):
            hinge = self.joints[name]

            # disable the built-in motor
            hinge.getMotor1D().setEnable(False) # False

            # engine
            engine = agxDriveTrain.Engine()
            engine.setPowerGenerator(
                agxPowerLine.TorqueGenerator(
                  engine.getRotationalDimension()
                )
            )
            engine.setThrottle(1.0)
            engine.setInertia(cfg.motor_inertia[i])
            pl.add(engine)

            # gear + actuator
            gear     = agxDriveTrain.HolonomicGear()
            gear.setGearRatio(cfg.gear_ratio[i])
            actuator = agxPowerLine.RotationalActuator(hinge)
            engine.connect(gear)
            gear.connect(actuator)

            # keep the lookup‐table for torque control
            self.actuators.append((name, engine.getPowerGenerator().getPowerTimeIntegralLookupTable()))

            # ------------------------------------------------------------------
            # 5) OPTIONAL END-EFFECTOR TOOL (cfg.tool_cfg)
            # ------------------------------------------------------------------
            tcfg = cfg.tool_cfg
            if tcfg is not None and tcfg.parent_link:
                #
                # (a)  Build the rigid body that will act as the tool
                #
                if tcfg.shape == "sphere":
                    geom = agxCollide.Geometry(agxCollide.Sphere(tcfg.radius))
                elif tcfg.shape == "box":
                    sx, sy, sz = tcfg.size
                    geom = agxCollide.Geometry(agxCollide.Box(sx, sy, sz))
                else:
                    raise ValueError(f"Unknown tool shape: {tcfg.shape!r}")

                tool_rb = agx.RigidBody(geom)
                tool_rb.setPosition(agx.Vec3(*tcfg.init_position))
                sim.add(tool_rb)
                self._register_body("tool", tool_rb)
                self.tool = tool_rb  

                #
                # (b) Weld it to the requested parent link with a Lock-joint
                #
                parent_rb = self.bodies[tcfg.parent_link]
                f1, f2 = agx.Frame(), agx.Frame()
                agx.Constraint.calculateFramesFromWorld(
                    tool_rb.getPosition(),
                    agx.Vec3.X_AXIS(),        # any axis is fine for a LockJoint
                    tool_rb,   f1,
                    parent_rb, f2
                )
                lock = agx.LockJoint(tool_rb, f1, parent_rb, f2)
                sim.add(lock)

                #
                # (c) Disable collisions against the requested list of links
                #
                for link_name in tcfg.disable_collisions_with or []:
                    agxUtil.setEnableCollisions(parent_rb if link_name == tcfg.parent_link
                                                else self.bodies[link_name],
                                                tool_rb,
                                                False)

        # Save the initial transforms
        self._init_transforms = [rb.getLocalTransform() for rb in self.bodies.values()]

    def reset(self):
        reset_bodies(self.bodies.values(), self._init_transforms)
        reset_constraints(self.joints.values())
        # Take a few simulation steps to get in a relaxed state
        for _ in range(10):
            self.sim.stepForward()
        self.sim.setTimeStamp(0.0)  # type: ignore

    # --- convenience accessors for link bodies  -----------------

    def get_link_position(self, name: str) -> agx.Vec3:
        """World-space CM position of the named rigid body."""
        return self.bodies[name].getPosition()

    def set_link_position(self, name: str, pos: agx.Vec3):
        """Teleport the named rigid body to `pos`."""
        self.bodies[name].setPosition(pos)

    def get_link_rotation(self, name: str) -> agx.Quat:
        """World-space orientation of the named rigid body."""
        return self.bodies[name].getRotation()

    def set_link_rotation(self, name: str, rot: agx.Quat):
        """Teleport the named rigid body to rotation `rot`."""
        self.bodies[name].setRotation(rot)

    # --- convenience for hinge joints  -------------------------

    def get_joint_angle(self, name):
        """Return the current angle (rad) of hinge `name`."""
        return self.joints[name].getAngle()

    def get_joint_angles(self, names):
        """Return a list of angles (rad) for each hinge in `names`."""
        return [self.get_joint_angle(n) for n in names]

    def get_joint_speed(self, name):
        """Return the current speed (rad/s) of hinge `name`."""
        return self.joints[name].getCurrentSpeed()

    def get_joint_speeds(self, names):
        """Return a list of speeds (rad/s) for each hinge in `names`."""
        return [self.get_joint_speed(n) for n in names]

    def apply_torques(self, torques: list[float]):
        # assumes self.actuators = list of (joint_name, lookupTable) for action joints
        for (name, lut), tau in zip(self.actuators, torques):
            lut.clear()
            lut.insertValue(0, float(tau))

    def clear_all_torque(self) -> None:
        """Zero every lookup table – call once per PRE_STEP."""
        for _, lut in self.actuators:
            lut.clear()

    # --- convenience for the tool  -------------------------
    def get_tool_position(self) -> agx.Vec3:
        """World-space CM position of the named rigid body."""
        return self.tool.getPosition()
    

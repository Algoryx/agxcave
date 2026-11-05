import agx
import agxCollide
import agxModel
import agxPowerLine
from typing import Any

import numpy as np
from agxPythonModules.utils.Struct import Struct

from agxPythonModules.agxRender.environment import simulation

# Settings for TwoBodyTire and rolling friction
tire_settings: dict[str, Any] = dict(
    {
        "stiffness": {
            "radial": 1.0e7,
            "lateral": 1.35e8,
            "bending": 1.35e8,
            "torsional": 1.06e8,
        },
        "damping_coefficient": {
            "radial": 6.0e5,
            "lateral": 2.0e6,
            "bending": 2.0e6,
            "torsional": 2.0e6,
        },
        "rolling_friction": 0.03,
    }
)


class WheelBogie:
    """
    This class sets up the wheel bogies of the forwarder. They require a special constrain,
    PlanetaryGear, to prevent wheels from lifting. This constraint connects to the drivetrain shafts
    directly, so the correct shafts are found for that.
    This class will also set up the TwoBodyTires for the wheels, and all the settings for that.
    """

    def __init__(self, pos: str, plx_model_path, vehicle_assembly):

        self.model_path = plx_model_path
        self.vehicle_assembly = vehicle_assembly

        self.name = pos

        self.swing = vehicle_assembly.getRigidBody(plx_model_path + ".Swing_" + pos)
        assert self.swing, f"Can't find rigid body 'Swing_{pos}"

        self.swing_hinge = vehicle_assembly.getConstraint(plx_model_path + ".hinge_bogie_" + pos)
        assert self.swing_hinge, "Cant find hinge connecting the swing and the chassis"
        self.swing_hinge = self.swing_hinge.asHinge()

        # Get all whell rigid bodies by finding all bodies where the name starts with "TrackWeel" AND any of the geometries has the collision group "Bogie_..."
        rear_tire = vehicle_assembly.getRigidBody(plx_model_path + ".RearTire_" + pos)
        front_tire = vehicle_assembly.getRigidBody(plx_model_path + ".FrontTire_" + pos)
        rear_rim = vehicle_assembly.getRigidBody(plx_model_path + ".RearRim_" + pos)
        front_rim = vehicle_assembly.getRigidBody(plx_model_path + ".FrontRim_" + pos)

        front_hinge_name = plx_model_path + ".hinge_bogie_front_wheel_" + pos
        front_hinge = vehicle_assembly.getConstraint(front_hinge_name)
        front_hinge = front_hinge.asHinge()
        assert isinstance(front_hinge, agx.Hinge), f"{front_hinge_name} is not a hinge"

        rear_hinge_name = plx_model_path + ".hinge_bogie_rear_wheel_" + pos
        rear_hinge = vehicle_assembly.getConstraint(plx_model_path + ".hinge_bogie_rear_wheel_" + pos)
        assert rear_hinge, plx_model_path + ".hinge_bogie_rear_wheel_" + pos
        rear_hinge = rear_hinge.asHinge()
        assert isinstance(rear_hinge, agx.Hinge), f"{rear_hinge_name} is not a hinge"

        self.rear_tire = rear_tire
        self.front_tire = front_tire
        self.wheel_hinges = [front_hinge, rear_hinge]

        # The wheel has an extra cylinder geometry for collisions. Find the radius of the wheel "collision cylinder"
        cylinders = list(
            filter(
                lambda g: g.getShapes()[0].asCylinder() is not None and g.getEnableCollisions(),
                front_tire.getGeometries(),
            )
        )
        assert len(cylinders) > 0, f"cant find any collision cylinders on the front wheel at position {pos}"
        cylinder: agxCollide.Cylinder = cylinders[0].getShapes()[0].asCylinder()
        assert cylinder, f"Can't collision cylinder geometry on front wheel at position {pos}"
        cylinders = list(
            filter(
                lambda g: g.getShapes()[0].asCylinder() is not None and g.getEnableCollisions(),
                rear_tire.getGeometries(),
            )
        )
        assert len(cylinders) > 0, f"cant find any collision cylinders on the rear wheel at position {pos}"
        self.wheel_radius = cylinder.getRadius()
        self.wheel_width = cylinder.getHeight()
        self.tire_material = cylinder.getGeometry().getMaterial()

        self.m_tires = []

        rim_radius = max(map(lambda g: g.getBoundingVolume().size().x(), rear_rim.getGeometries())) / 2
        rim_radius = 0.6365 * 0.5

        assert (rim_radius - self.wheel_radius / 2) < 0.1, "check that rim radius is correct"

        # Reset the rim and tire center of mass
        # (NOTE: this will affect the vehicle's CoM)
        # self.rear_tire.setCmLocalTranslate(agx.Vec3(0, 0, 0))
        # self.front_tire.setCmLocalTranslate(agx.Vec3(0, 0, 0))
        # rear_rim.setCmLocalTranslate(agx.Vec3(0, 0, 0))
        # front_rim.setCmLocalTranslate(agx.Vec3(0, 0, 0))

        # Adjust the twobodytire's axis of rotation
        rot = agx.AffineMatrix4x4.rotate(np.pi / 2, np.pi / 2, 0, 0)

        # TwoBodyTires
        self.m_tires.append(agxModel.TwoBodyTire(self.front_tire, self.wheel_radius, front_rim, rim_radius, rot))
        self.m_tires.append(agxModel.TwoBodyTire(self.rear_tire, self.wheel_radius, rear_rim, rim_radius, rot))
        for tire in self.m_tires:
            simulation().add(tire)
            vehicle_assembly.add(tire)

        # These hinge motors on the wheels are only used during vehicle deployment on the terrain
        # and are not used during data collection.
        self.motors: list[agx.Motor1D] = [front_hinge.getMotor1D(), rear_hinge.getMotor1D()]
        for motor in self.motors:
            motor.setEnable(False)
            motor.setForceRange(agx.RangeReal(-4e4, 4e4))

        self.update_tire_settings()
        self.setup_planetary_gear()

    def update_tire_settings(self):
        for tire, location in zip(self.m_tires, ["rear", "front"]):
            if location == "rear":
                multiplier = 1
            else:
                multiplier = 1

            tire.setStiffness(tire_settings["stiffness"]["radial"] * multiplier, agxModel.TwoBodyTire.RADIAL)
            tire.setStiffness(tire_settings["stiffness"]["lateral"] * multiplier, agxModel.TwoBodyTire.LATERAL)
            tire.setStiffness(tire_settings["stiffness"]["bending"] * multiplier, agxModel.TwoBodyTire.BENDING)
            tire.setStiffness(tire_settings["stiffness"]["torsional"] * multiplier, agxModel.TwoBodyTire.TORSIONAL)

            tire.setDampingCoefficient(
                tire_settings["damping_coefficient"]["radial"] * multiplier, agxModel.TwoBodyTire.RADIAL
            )
            tire.setDampingCoefficient(
                tire_settings["damping_coefficient"]["lateral"] * multiplier, agxModel.TwoBodyTire.LATERAL
            )
            tire.setDampingCoefficient(
                tire_settings["damping_coefficient"]["bending"] * multiplier, agxModel.TwoBodyTire.BENDING
            )
            tire.setDampingCoefficient(
                tire_settings["damping_coefficient"]["torsional"] * multiplier, agxModel.TwoBodyTire.TORSIONAL
            )
            tire.getHinge().setSolveType(agx.Constraint.DIRECT)

        for hinge in self.wheel_hinges:
            # Enable the friction controller in the hinge to emulate rolling resistance.
            hinge.getFrictionController().setEnable(True)
            hinge.getFrictionController().setFrictionCoefficient(self.wheel_radius * tire_settings["rolling_friction"])

    @property
    def wheels(self) -> list[agx.RigidBody]:
        # Tires are used in sim to find the position of the tires relative ground
        return [self.front_tire, self.rear_tire]

    def set_speed(self, speed):
        for motor in self.motors:
            motor.setSpeed(speed)

    def get_speed(self):
        return self.motors[0].getSpeed()

    def setup_planetary_gear(self):
        pl = agxPowerLine.PowerLine.find(simulation(), "OpenPlxPowerLine")
        assert pl is not None, "Could not find: OpenPlxPowerLine"
        shaft_unit = pl.getUnit(self.model_path + ".drive_train.diff_shaft_" + self.name)
        assert shaft_unit, "Could not find: " + self.model_path + ".drive_train.diff_shaft_" + self.name
        shaft_dim = shaft_unit.getActiveDimension(0)

        # Planetary gear assembly
        sun = shaft_dim.getOrReserveBody()

        carrier = self.wheels[0]
        carrier2 = self.wheels[1]
        carrier_hinge = self.wheel_hinges[0]
        carrier_hinge2 = self.wheel_hinges[1]
        ring = self.swing
        ring_hinge = self.swing_hinge

        planetaryGearAssembly = Struct({})
        planetaryGearAssembly.sun = sun
        planetaryGearAssembly.carrier = carrier
        planetaryGearAssembly.carrier_hinge = carrier_hinge
        planetaryGearAssembly.carrier2 = carrier2
        planetaryGearAssembly.carrier_hinge2 = carrier_hinge2
        planetaryGearAssembly.ring = ring
        planetaryGearAssembly.ring_hinge = ring_hinge

        planetary_gear = PlanetaryGear(planetaryGearAssembly)
        simulation().add(planetary_gear.sun_carrier_constraint)
        simulation().add(planetary_gear.sun_ring_constraint)
        simulation().add(planetary_gear.carrier_lock_constraint)


class PlanetaryGear:
    """ "
    PlanetaryGear Class

    This class simulates the planetary gear interaction.

    Usage:
    - planetary_gear = PlanetaryGear()
    - simulation().add(planetary_gear.sun_carrier_constraint)
    - simulation().add(planetary_gear.sun_ring_constraint)
    - simulation().add(planetary_gear.carrier_lock_constraint)
    """

    def __init__(self, machineary):
        self.sun = machineary.sun
        self.ring = machineary.ring
        self.carrier = machineary.carrier
        self.carrier2 = machineary.carrier2

        self.ring_hinge = machineary.ring_hinge
        self.carrier_hinge = machineary.carrier_hinge
        self.carrier_hinge2 = machineary.carrier_hinge2

        # Here, the sun and ring teeth can be user-defined.
        self.sun_teeth = 20
        self.ring_teeth = 80

        # Add sun carrier interaction
        self.sun_carrier_constraint = self.SunCarrier(
            self.sun, self.carrier, self.carrier_hinge, self.sun_teeth, self.ring_teeth
        )

        # Add sun ring interaction
        self.sun_ring_constraint = self.SunRing(self.sun, self.ring, self.ring_hinge)

        # Add carrier lock constraint
        self.carrier_lock_constraint = self.CarrierLock(
            self.carrier, self.carrier_hinge, self.carrier2, self.carrier_hinge2
        )

    class CarrierLock(agx.GenericConstraint):
        """
        Differential lock inbetween the two carriers.

        This will ensure the two wheels rotating at the same speed.
        """

        def __init__(self, carrier, carrier_hinge, carrier2, carrier_hinge2):
            carrier_frame = carrier_hinge.getAttachment(0).getFrame()
            carrier2_frame = carrier_hinge2.getAttachment(0).getFrame()
            super().__init__(carrier, carrier_frame, carrier2, carrier2_frame)
            self.customized_constraint = self.GenericElementaryConstraint(carrier_hinge, carrier_hinge2)
            self.addElementaryConstraint("SA", self.customized_constraint)

        class GenericElementaryConstraint(agx.GenericElementaryConstraint):
            def __init__(self, hinge1, hinge2):
                super().__init__(1)

                self.hinge1 = hinge1
                self.hinge2 = hinge2

                self.getRegularizationParameters(0).setType(agx.RegularizationParameters.NONHOLONOMIC)
                self.getRegularizationParameters(0).setCompliance(1e-12)

            def onWriteData(self, constraintData: agx.GenericConstraintData):
                rb1Data: agx.GenericConstraintBodyData = constraintData.getBodyDataAt(0)
                rb2Data: agx.GenericConstraintBodyData = constraintData.getBodyDataAt(1)
                n1 = self.hinge1.getAttachmentPair().getAttachment1().get(agx.Attachment.N)
                n2 = self.hinge2.getAttachmentPair().getAttachment1().get(agx.Attachment.N)
                rb1Data.setJacobian(0, agx.Vec3(), n1)
                rb2Data.setJacobian(0, agx.Vec3(), n2)

    class SunRing(agx.GenericConstraint):
        """
        Sun Ring constraint.
        """

        def __init__(self, sun, ring, ring_hinge):
            frame2 = ring_hinge.getAttachment(1).getFrame()
            frame1 = frame2
            super().__init__(sun, frame1, ring, frame2)
            self.customized_constraint = self.GenericElementaryConstraint(ring_hinge)
            self.addElementaryConstraint("SA", self.customized_constraint)

        class GenericElementaryConstraint(agx.GenericElementaryConstraint):
            def __init__(self, hinge):
                super().__init__(1)
                self.hinge = hinge
                self.getRegularizationParameters(0).setType(agx.RegularizationParameters.NONHOLONOMIC)
                self.getRegularizationParameters(0).setCompliance(1e-12)

            def onWriteData(self, constraintData: agx.GenericConstraintData):
                rb1Data: agx.GenericConstraintBodyData = constraintData.getBodyDataAt(0)
                rb2Data: agx.GenericConstraintBodyData = constraintData.getBodyDataAt(1)
                n = self.hinge.getAttachmentPair().getAttachment1().get(agx.Attachment.N)
                rb1Data.setJacobian(0, agx.Vec3(), agx.Vec3.Y_AXIS())
                rb2Data.setJacobian(0, agx.Vec3(), -n)

    class SunCarrier(agx.GenericConstraint):
        """
        SunCarrier Class

        In fact, this is the three-body constraint, among, sun, ring and carrier.

        But we replace the ring rotation with the Sun's Y degree of freedom, then it becomes
        a binary constraint inbetween sun and the carrier.
        """

        def __init__(self, sun, carrier, carrier_hinge, sun_teeth, ring_teeth):
            carrier_frame = carrier_hinge.getAttachment(0).getFrame()
            sun_frame = carrier_frame
            super().__init__(sun, sun_frame, carrier, carrier_frame)
            self.customized_constraint = self.GenericElementaryConstraint(carrier_hinge, sun_teeth, ring_teeth)
            self.addElementaryConstraint("SA", self.customized_constraint)

        class GenericElementaryConstraint(agx.GenericElementaryConstraint):
            """
            Add some notations.
            """

            def __init__(self, carrier_hinge, sun_teeth, ring_teeth):
                super().__init__(1)
                self.hinge = carrier_hinge
                self.sun_teeth = sun_teeth
                self.ring_teeth = ring_teeth

                self.getRegularizationParameters(0).setType(agx.RegularizationParameters.NONHOLONOMIC)
                self.getRegularizationParameters(0).setCompliance(1e-12)

            def onWriteData(self, constraintData: agx.GenericConstraintData):
                rb1Data: agx.GenericConstraintBodyData = constraintData.getBodyDataAt(0)
                rb2Data: agx.GenericConstraintBodyData = constraintData.getBodyDataAt(1)
                n = self.hinge.getAttachmentPair().getAttachment1().get(agx.Attachment.N)
                rb1Data.setJacobian(0, agx.Vec3(), agx.Vec3(1, self.ring_teeth / self.sun_teeth, 0))
                rb2Data.setJacobian(0, agx.Vec3(), -(self.sun_teeth + self.ring_teeth) / self.sun_teeth * n)

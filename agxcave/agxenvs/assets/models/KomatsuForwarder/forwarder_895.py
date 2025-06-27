import os
import numpy as np

import agx
import agxOSG
import agxIO

from agxcave.agxenvs.assets.models.KomatsuForwarder.wheel_bogie import WheelBogie
from agxcave.agxenvs.assets.models.KomatsuForwarder.inertial_measurement_unit import InertialMeasurementUnit
from agxcave.agxenvs.assets.models.KomatsuForwarder.engine_control import EngineControl
from agxcave.agxenvs.assets.signals import Signals

from agxPythonModules.utils.environment import simulation, application, root

class Forwarder895:
    """
    Create a komatsu forwarder from a given plx-file. This class will set up:
    - Signals for controlling the forwarder (forward speed and steering speed)
    - A special EngineControl class is added as a listener to control the toque of the engine
    - An IMU in the front of the vehicle
    - Planetary Gears at the wheel bogies for correct behaviour of them
    - TwoBodyTires are set up for all wheels
    """

    def __init__(self, openplx_file, model_name):
        self.filename = openplx_file
        self.plx_model_name = model_name

        file_path = os.path.dirname(os.path.abspath(__file__))
        result = application().loadOpenPlxFile(os.path.join(file_path, self.filename), root())
        self.openplx_scene = result.scene()
        self.assembly = result.assembly()

        positions = ['fl', 'fr', 'rl', 'rr']
        self.bogies : list[WheelBogie] = []

        for pos in positions:
            bogie = WheelBogie(pos, self.plx_model_name, self.assembly)
            self.bogies.append(bogie)

        front_frame = self.assembly.getRigidBody(self.plx_model_name + ".FrontFrame")
        assert front_frame
        # Transform of front_frame is a bit twisted for some reason, this is the transform needed to
        # get the observer frame straight
        transform = agx.AffineMatrix4x4(0.997841, 0.0631858, -0.0179085, 0,
                                        -0.00855103, -0.145365, -0.989341, 0,
                                        -0.0651156, 0.987358, -0.144511, 0,
                                        0, 0, 0, 1)
        self.observer = agx.ObserverFrame('Observer', front_frame, transform)
        self.imu = InertialMeasurementUnit(self.observer, agx.EulerAngles(0, 0, -np.pi / 2, agx.EulerConvention.ZYXr))

        self.signals = Signals(simulation(), result, "signal_interface")

        self.engine_control = EngineControl(self.signals, self.imu)
        simulation().add(self.engine_control)

        # Read file with load bodies
        agxIO.readFile("Load.agx", simulation(), self.assembly.get())
        self.loads = [simulation().getRigidBody("LoadBottom"), simulation().getRigidBody("LoadTop")]
        for load in self.loads:
            load.setEnable(False)

        self.rear_frame = self.assembly.getRigidBody(self.plx_model_name + ".RearFrame")


    def add_load(self, half_load = False, visual = True):
        """
        Add a load that is a body with mass, that is attached to the rear frame. The body will not collide.
        half_load - only half of the load will be added, default is full
        visual - add a visual for the load. Default on.
        """
        inds = [0, 1]
        if half_load:
            inds = [0]
        for i in inds:
            self.loads[i].setEnable(True)
            simulation().add(agx.LockJoint(self.loads[i], self.rear_frame))
            if visual:
                agxOSG.createVisual(self.loads[i], root())

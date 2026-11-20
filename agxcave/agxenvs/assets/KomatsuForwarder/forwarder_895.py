from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, override

import agx
import agxOSG
import agxPowerLine
import agxSDK
import numpy as np
from agxPythonModules.utils.environment import root
from agxPythonModules.tools.read_file import SimulationFile

from agxcave.agxenvs.assets.articulation import Articulation, powerline_shaft_transforms, reset_powerline
from agxcave.agxenvs.assets.KomatsuForwarder.wheel_bogie import WheelBogie
from agxcave.agxenvs.assets.KomatsuForwarder.engine_control import EngineControl

if TYPE_CHECKING:
    from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895_cfg import KomatsuForwarderCfg

logger = logging.getLogger(__name__)


class Forwarder895(Articulation):
    """
    Create a komatsu forwarder from a given plx-file. This class will set up:
    - Signals for controlling the forwarder (forward speed and steering speed)
    - A special EngineControl class is added as a listener to control the toque of the engine
    - A reference frame in the front of the vehicle
    - Planetary Gears at the wheel bogies for correct behaviour of them
    - TwoBodyTires are set up for all wheels
    """

    cfg: KomatsuForwarderCfg
    bogies: list[WheelBogie]

    def __init__(self, cfg: KomatsuForwarderCfg):
        super().__init__(cfg)

    @override
    def _initialize_model_components(self) -> None:
        model_path = self.cfg.plx_cfg.get_full_model_name()
        positions = ["fl", "fr", "rl", "rr"]
        self.bogies = [WheelBogie(p, model_path, self._assembly) for p in positions]

        self.observer = self.get_observer_frame("FrontFrame.front_frame_observer")
        self.engine_control = EngineControl(self.joint_interface.signals, self.observer)
        self.sim.add(self.engine_control)

        self.rear_frame = self.get_rigid_body("RearFrame")

        self.loads = self.setup_load()
        self.remove_load()

    @override
    def _capture_additional_reset_state(self) -> None:
        # The drivetrain and grapple shafts, and their start transforms to restore on reset
        powerline = agxPowerLine.PowerLine.find(self.sim, "OpenPlxPowerLine")
        if powerline is None:
            raise RuntimeError("Could not find: OpenPlxPowerLine")
        self._powerline: agxPowerLine.PowerLine = powerline
        self._shaft_transforms = powerline_shaft_transforms(powerline, exclude=self._bodies)

    @override
    def _reset_internal_state(self) -> None:
        # The grapple's coupled drivetrain holds the claws at an angle, so restore the shafts' rotation too
        reset_powerline(self._powerline, self._shaft_transforms)

    @override
    def close(self) -> None:
        self.engine_control.close()
        super().close()

    def apply_vehicle_command(self, cmd: dict[str, float]) -> None:
        speed = cmd.get("speed", 0.0)
        steering = cmd.get("steering", 0.0)

        # drive
        self.engine_control.set_target_speed(speed)
        angular_speed = speed / self.bogies[0].wheel_radius

        final_ratio = float(np.prod([6.0, 3.0]))
        self.joint_interface.signals.send("engine_velocity_input", abs(final_ratio * angular_speed))
        if speed < 0:
            self.joint_interface.signals.send("gear_input", -1)
        elif speed > 0:
            self.joint_interface.signals.send("gear_input", 1)

        # steering
        self.joint_interface.signals.send("articulation_hinge_velocity_input", -steering)

    def setup_load(self) -> tuple[agx.RigidBody, ...]:
        # Read file with load bodies, needs to be read into temp-simulation to not overwrite things
        # in current simulation
        temp_sim = agxSDK.Simulation()
        data = SimulationFile(simulation=temp_sim, root=root())
        load_assembly = agxSDK.Assembly()
        load_dir = os.path.join(os.path.dirname(__file__), "Load.agx")
        if not data.load(load_dir, parent=load_assembly):
            raise FileNotFoundError(f"Unable to load load model: {load_dir}")
        del data
        del temp_sim
        self._assembly.add(load_assembly)

        load_bottom = self.sim.getRigidBody("LoadBottom")
        load_top = self.sim.getRigidBody("LoadTop")
        if load_bottom is None:
            raise RuntimeError(f"Bottom load missing from {load_dir}")
        if load_top is None:
            raise RuntimeError(f"Top load missing from {load_dir}")
        loads = (load_bottom, load_top)
        for load in loads:
            self._assembly.add(agx.LockJoint(load, self.rear_frame))

        return loads

    def add_load(self, half_load=False, visual=True):
        """
        Add a load that is a body with mass, that is attached to the rear frame.
        The body will not collide.
        half_load - only half of the load will be added, default is full
        visual - add a visual for the load. Default on.
        """
        inds = [0, 1]
        if half_load:
            inds = [0]
        for i in inds:
            self.loads[i].setEnable(True)
            if visual:
                agxOSG.createVisual(self.loads[i], root())

    def remove_load(self, remove_all=True):
        """
        Remove load body/bodies from the forwarder.
        remove_all - all loads are removed if True, otherwise remove the topmost enabled load body.
                     Default True.
        """
        load_inds = [0, 1]
        if not remove_all:
            if self.loads[1].isEnabled():
                load_inds = [1]
            else:
                load_inds = [0]
        for i in load_inds:
            self.loads[i].setEnable(False)
            for geom in self.loads[i].getGeometries():
                node = agxOSG.findGeometryNode(geom, root())
                if node:
                    node.removeFromParents()

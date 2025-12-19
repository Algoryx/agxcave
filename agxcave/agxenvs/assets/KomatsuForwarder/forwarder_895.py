from __future__ import annotations

import os
import logging
from typing import TYPE_CHECKING, Dict, List
import numpy as np

import agx
import agxOSG
import agxSDK

from agxPythonModules.utils.environment import application, root
from agxPythonModules.tools.read_file import SimulationFile

from agxcave.agxenvs.assets.articulation import Articulation, EndEffector
from agxcave.agxenvs.assets.articulation import reset_bodies, reset_constraints
from agxcave.agxenvs.assets.KomatsuForwarder.wheel_bogie import WheelBogie
from agxcave.agxenvs.assets.inertial_measurement_unit import InertialMeasurementUnit
from agxcave.agxenvs.assets.KomatsuForwarder.engine_control import EngineControl
from agxcave.agxenvs.control import JointInterface


if TYPE_CHECKING:
    from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895_cfg import KomatsuForwarderCfg

logger = logging.getLogger(__name__)


class Forwarder895(Articulation):
    """
    Create a komatsu forwarder from a given plx-file. This class will set up:
    - Signals for controlling the forwarder (forward speed and steering speed)
    - A special EngineControl class is added as a listener to control the toque of the engine
    - An IMU in the front of the vehicle
    - Planetary Gears at the wheel bogies for correct behaviour of them
    - TwoBodyTires are set up for all wheels
    """

    cfg: KomatsuForwarderCfg
    joint_interface: JointInterface
    materials: Dict[str, agx.Material]
    bogies: list[WheelBogie]
    tool: EndEffector

    def __init__(self, cfg: KomatsuForwarderCfg):
        super().__init__(cfg)

    def _initialize_impl(self):

        self._openplx_result = application().loadOpenPlxFile(
            str(self.cfg.plx_cfg.model_path), root()
        )
        self._assembly = self._openplx_result.assembly().get()  # type: ignore

        self.joint_interface = JointInterface(self)

        positions = ["fl", "fr", "rl", "rr"]
        self.bogies = [WheelBogie(p, self.cfg.plx_model_name, self._assembly) for p in positions]

        front_frame = self._assembly.getRigidBody(self.cfg.plx_model_name + ".FrontFrame")
        # Transform of front_frame is a bit twisted for some reason, this is the transform needed to
        # get the observer frame straight
        transform = agx.AffineMatrix4x4(
            0.997841,
            0.0631858,
            -0.0179085,
            0.0,
            -0.00855103,
            -0.145365,
            -0.989341,
            0.0,
            -0.0651156,
            0.987358,
            -0.144511,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
        )
        self.observer = agx.ObserverFrame("Observer", front_frame, transform)
        self.imu = InertialMeasurementUnit(
            self.observer, agx.EulerAngles(0, 0, -np.pi / 2, agx.EulerConvention.ZYXr)
        )

        # Reference body for reconfiguration and bucket for convenience
        self.ref_body = self._assembly.getRigidBody(
            f"{self.cfg.plx_model_name}.FrontFrame"
        )  # type: ignore
        self.tool = EndEffector(f"{self.cfg.plx_model_name}.Gripper", "gripper_material")

        self.engine_control = EngineControl(self.joint_interface.signals, self.imu)
        self.sim.add(self.engine_control)

        self.rear_frame = self._assembly.getRigidBody(self.cfg.plx_model_name + ".RearFrame")

        self.loads = self.setup_load()
        self.remove_load()

        self.materials = self._setup_materials()

        # Cache constraints, bodies and transforms
        self._bodies = list(self._assembly.getRigidBodies())  # type: ignore
        self._constraints = list(self._assembly.getConstraints())  # type: ignore

        if self.cfg.init_state.joint_pos is not None:
            self.set_joint_positions(
                self.cfg.init_state.joint_pos,
                prefer=self.cfg.init_state.prefer,
                rebind=self.cfg.init_state.rebind,
            )

        self.cache_body_transforms()

    def reset(self):
        reset_bodies(self._bodies, self._body_transforms)
        reset_constraints(self._constraints, rebind=False)

        # This is for the entire assembly relative to the world frame
        self._assembly.setPosition(self._assembly_transform.getTranslate())
        self._assembly.setRotation(self._assembly_transform.getRotate())

        # Take a few simulation steps to get in a relaxed state
        self._set_locked_at_zero_speed(True)

        for _ in range(5):
            self.sim.stepForward()

        self._set_locked_at_zero_speed(False)

    def apply_vehicle_command(self, cmd: dict[str, float]) -> None:
        speed = cmd.get("speed", 0.0)
        steering = cmd.get("steering", 0.0)

        # drive
        self.engine_control.set_target_speed(speed)
        angular_speed = speed / self.bogies[0].wheel_radius  # type: ignore

        final_ratio = float(np.prod([6.0, 3.0]))
        self.joint_interface.signals.send(
            "engine_velocity_input", abs(final_ratio * angular_speed)
        )
        if speed < 0:
            self.joint_interface.signals.send("gear_input", -1)
        elif speed > 0:
            self.joint_interface.signals.send("gear_input", 1)

        # steering
        self.joint_interface.signals.send("articulation_hinge_velocity_input", -steering)

    def configure_friction_model(self, cm: agx.ContactMaterial):
        solve_type = agx.FrictionModel.DIRECT
        model = agx.ScaleBoxFrictionModel(solve_type)
        cm.setFrictionModel(model)

    def _setup_materials(self) -> Dict[str, agx.Material]:
        tire_material = self.bogies[0].tire_material
        return {"tool": self.tool.material, "tires": tire_material}

    def setup_load(self) -> List[agx.RigidBody]:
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
        loads = [self.sim.getRigidBody("LoadBottom"), self.sim.getRigidBody("LoadTop")]
        for load in loads:
            self._assembly.add(agx.LockJoint(load, self.rear_frame))

        return loads  # type: ignore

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
            self.loads[i].setEnable(True)  # type: ignore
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
            for geom in self.loads[i].getGeometries():  # type: ignore
                node = agxOSG.findGeometryNode(geom, root())
                if node:
                    node.removeFromParents()

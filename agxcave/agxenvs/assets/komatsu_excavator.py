from __future__ import annotations

import os
from typing import TYPE_CHECKING, List, Any
import agxOSG
import agxVehicle

import openplx

from agxPythonModules.utils.environment import simulation, application, root
from agxPythonModules.agxGym.envs.models.model_utils import (
    reset_bodies,
    reset_constraints,
)
from agxcave.agxenvs.assets.articulation import Articulation
from agxcave.agxenvs.assets.signals import Signals

if TYPE_CHECKING:
    from agxcave.agxenvs.assets.komatsu_excavator_cfg import KomatsuExcavatorCfg


class KomatsuExcavator(Articulation):

    cfg: KomatsuExcavatorCfg
    tracks: List
    result: Any
    model_path: str
    _bodies: List
    _constraints: List
    _init_transforms: List
    signals: Signals

    def __init__(self, cfg: KomatsuExcavatorCfg, sim=None):
        # Articulation.__init__ will call _initialize_impl() then _create_visual()
        super().__init__(cfg, sim)

    def _initialize_impl(self):

        # Load OpenPLX scene
        dir_path = os.path.dirname(os.path.abspath(__file__))
        self.model_path = os.path.join(dir_path, "models", "KomatsuExcavator")
        file_path = os.path.join(self.model_path, "excavator.openplx")
        result = application().loadOpenPlxFile(file_path, root())

        # add visual for the tracks
        tracks = [agxVehicle.Track.find(simulation(), "KomatsuExcavator.right_track"),
                  agxVehicle.Track.find(simulation(), "KomatsuExcavator.left_track")]
        self._setup_track_visual(tracks)

        assembly = result.assembly()
        self._bodies = list(assembly.getRigidBodies()) + [
            rb for track in tracks for rb in track.getRigidBodies()
        ]
        self._constraints = list(assembly.getConstraints())
        self._init_transforms = [rb.getLocalTransform() for rb in self._bodies]

        # add signals attribute
        # TODO should we pass this to the parent or parents parent?
        self.signals = Signals(result, self.cfg.signal_interface_name)

    def reset(self):
        reset_bodies(self._bodies, self._init_transforms)
        reset_constraints(self._constraints)
        for _ in range(10):
            simulation().stepForward()
        simulation().setTimeStamp(0.0)  # type: ignore

    # Control methods delegate entirely to SignalHandler
    def set_left_track_driving_speed(self, speed: float):
        self.signals.send_input("drive_l", speed)

    def set_right_track_driving_speed(self, speed: float):
        self.signals.send_input("drive_r", speed)

    def set_cyl_speed(self, speed: float, cyl_name: str):
        key_map = {
            "arm_cyl": "arm",
            "bucket_cyl": "bucket",
            "right_boom_cyl": "boom",
            "left_boom_cyl": "boom",
            "right_tilt_cyl": "tilt",
            "left_tilt_cyl": "tilt",
        }
        self.signals.send_input(key_map.get(cyl_name, cyl_name), speed)

    def set_body_rot_speed(self, speed: float):
        self.signals.send_input("spin", speed)

    def set_bucket_rot_speed(self, speed: float):
        self.signals.send_input("bucket_rot", speed)

    def set_cyl_force_range(self, min_f: float, max_f: float, cyl_name: str):
        vec = openplx.Math.Vec2.from_xy(min_f, max_f)
        key = cyl_name.replace("_cyl", "") + "_force_range"
        self.signals.send_input(key, vec)

    def get_body_rot_position(self) -> float:
        return self.signals.get_angle("spin_angle")

    def get_bucket_rot_position(self) -> float:
        return self.signals.get_angle("bucket_rot_angle")

    def get_body_rot_speed(self) -> float:
        return self.signals.get_output("spin_speed")

    def get_bucket_rot_speed(self) -> float:
        return self.signals.get_output("bucket_rot_speed")

    def get_cylinder_speed(self, cyl_name: str) -> float:
        return self.signals.get_output(f"{cyl_name}_speed")

    def get_cylinder_position(self, cyl_name: str) -> float:
        return self.signals.get_output(f"{cyl_name}_pos")

    def get_cylinder_force(self, cyl_name: str) -> float:
        return self.signals.get_output(f"{cyl_name}_force")

    def get_cylinder_force_range(self, cyl_name: str):
        return self.signals.get_output(f"{cyl_name}_force_range")

    def get_frame_position(self, name: str):
        return self.signals.get_output(f"{name}_frame_pos")

    def get_frame_rpy(self, name: str):
        return self.signals.get_output(f"{name}_frame_rpy")

    def _setup_track_visual(self, tracks: List):
        # [0.001].scale in the name scales the obj mesh
        shoe_visual_data = agxOSG.readNodeFile(
            os.path.join(self.model_path, "excavator_shoe.obj.[0.001].scale"),
            False,
        )
        shoe_visual_transform = agxOSG.Transform()
        shoe_visual_transform.addChild(shoe_visual_data)

        for track in tracks:
            it = track.nodes().begin()
            while it != track.nodes().end():
                node = it.get()
                geom = node.getRigidBody().getGeometries()[0]
                # Remove the box visual create by plx
                old_gn = agxOSG.findGeometryNode(geom, root())
                old_gn.removeFromParents()
                # Add new visual, using obj-file
                gn = agxOSG.GeometryNode(geom)
                gn.addChild(shoe_visual_transform)
                root().addChild(gn)

                it.inc()

    def get_mass(self):
        """
        Get total mass of excavator
        """
        mass = 0
        bodies = simulation().getRigidBodies()
        for body in bodies:
            mass += body.getMassProperties().getMass()

        return mass

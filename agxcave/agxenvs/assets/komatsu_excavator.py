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

        # Adding visual for the tracks needs special attention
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
        assert self.cfg.signal_interface_name, (
            f"'signal_interface_name must' be set in cfg for {type(self).__name__}.")
        self.signals = Signals(simulation(), result, self.cfg.signal_interface_name)

    def reset(self):
        reset_bodies(self._bodies, self._init_transforms)
        reset_constraints(self._constraints)
        # Take a few simulation steps to get in a relaxed state
        for _ in range(10):
            simulation().stepForward()
        simulation().setTimeStamp(0.0)  # type: ignore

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

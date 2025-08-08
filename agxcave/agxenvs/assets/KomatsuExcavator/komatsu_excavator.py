from __future__ import annotations

import os
import logging
from typing import TYPE_CHECKING, Dict, List

import agx
import agxOSG
import agxUtil
import agxVehicle

from agxPythonModules.utils.environment import simulation, application, root
from agxcave.agxenvs.assets.articulation import Articulation
from agxcave.agxenvs.assets.articulation import reset_bodies, reset_constraints
from agxcave.agxenvs.assets.signals import Signals

if TYPE_CHECKING:
    from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import KomatsuExcavatorCfg

logger = logging.getLogger(__name__)


class KomatsuExcavator(Articulation):

    cfg: KomatsuExcavatorCfg
    model_path: str
    signals: Signals
    bucket_body: agx.RigidBody
    materials: Dict[str, agx.Material]
    tracks: List

    def __init__(self, cfg: KomatsuExcavatorCfg, sim=None):
        super().__init__(cfg, sim)

    def _initialize_impl(self):

        # Load OpenPLX scene
        self.model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "openPLX")
        scene_result = application().loadOpenPlxFile(
            os.path.join(self.model_path, "excavator_scene.openplx"), root()
        )
        self._assembly = scene_result.assembly().getAssembly("Scene.excavator")

        # add signals attribute and reconfigure request
        self.signals = Signals(simulation(), scene_result, self.cfg.signal_interface_name)

        # Reference body for reconfiguration and bucket for convenience
        self.ref_body = self._assembly.getRigidBody("Scene.excavator.Body")  # type: ignore
        self.tool = self._assembly.getRigidBody("Scene.excavator.Bucket")  # type: ignore
        self.tracks = self._setup_tracks()

        # Cache constraints, bodies and transforms
        self._bodies = self._collect_bodies()
        self._constraints = list(self._assembly.getConstraints())  # type: ignore

        self._rr = agxUtil.ReconfigureRequest()

        if self.cfg.init_joint_pos:
            self.set_joint_positions(self.cfg.init_joint_pos)
        self.cache_body_transforms()

        self.materials = self._setup_materials()

    def reset(self):
        reset_bodies(self._bodies, self._body_transforms)
        reset_constraints(self._constraints, rebind=False)

        # Take a few simulation steps to get in a relaxed state
        self._set_locked_at_zero_speed(True)

        for _ in range(20):
            self.sim.stepForward()
        self.sim.setTimeStamp(0.0)  # type: ignore

        self._set_locked_at_zero_speed(False)

    def _setup_materials(self) -> Dict[str, agx.Material]:
        bucket_material = agx.Material("KomatsuExcavator.bucket_material")
        assert self.tool, "Cannot setup material for None type tool"
        self.apply_material(bucket_material, self.tool)

        # track material already exists
        mgr = self.sim.getMaterialManager()
        track_material = mgr.getMaterial("excavator.ExcavatorTrackMaterial")
        assert track_material, "None type track material."

        return {"tool": bucket_material, "tracks": track_material}

    def configure_friction_model(self, cm: agx.ContactMaterial):
        half_mass = 0.5 * self.get_mass()
        ref_frame = self.ref_body.getFrame()
        primary_direction = agx.Vec3.Y_AXIS()
        solve_type = agx.FrictionModel.DIRECT
        scale_with_depth = False

        model = agx.ConstantNormalForceOrientedBoxFrictionModel(
            half_mass, ref_frame, primary_direction, solve_type, scale_with_depth
        )
        cm.setFrictionModel(model)

    def _collect_bodies(self) -> List[agx.RigidBody]:
        # collect all bodies
        bodies = list(self._assembly.getRigidBodies())  # type: ignore
        for track in self.tracks:
            bodies.extend(track.getRigidBodies())
        return bodies

    def _setup_tracks(self):
        # [0.001].scale in the name scales the obj mesh
        shoe_visual_data = agxOSG.readNodeFile(
            os.path.join(os.path.dirname(__file__), "excavator_shoe.obj.[0.001].scale"),
            False,
        )
        shoe_visual_transform = agxOSG.Transform()
        shoe_visual_transform.addChild(shoe_visual_data)

        sim = simulation()
        track_ids = [
            "Scene.excavator.right_track",
            "Scene.excavator.left_track",
        ]
        tracks = [agxVehicle.Track.find(sim, tid) for tid in track_ids]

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

        return tracks

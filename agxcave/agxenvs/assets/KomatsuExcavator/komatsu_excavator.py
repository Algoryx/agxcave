# Viktor Wiberg | viktor.wiberg@algoryx.com
# Karam Daaboul | daaboul@fzi.de

from __future__ import annotations

import os
import logging
from typing import TYPE_CHECKING, Dict, List

import agx
import agxOSG
import agxVehicle

from agxPythonModules.utils.environment import simulation, application, root, init_app
from agxcave.agxenvs.assets.articulation import Articulation, EndEffector
from agxcave.agxenvs.assets.articulation import reset_bodies, reset_constraints
from agxcave.agxenvs.assets.inertial_measurement_unit import InertialMeasurementUnit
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
    tool: EndEffector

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
        g_observer = self._set_bucket_tip()
        self.tool = EndEffector("Scene.excavator.Bucket", "bucket_material", g_observer)
        self.tracks = self._setup_tracks()

        # Cache constraints, bodies and transforms
        self._bodies = self._collect_bodies()
        self._constraints = list(self._assembly.getConstraints())  # type: ignore

        b1 = simulation().getObserver("Scene.excavator.Body.B1_ObserverBase")
        self.imu = InertialMeasurementUnit(b1)  # type: ignore

        if self.cfg.init_joint_pos:
            self.set_joint_positions(self.cfg.init_joint_pos)
        self.cache_body_transforms()

        self.materials = self._setup_materials()

    def reset(self):
        reset_bodies(self._bodies, self._body_transforms)
        reset_constraints(self._constraints, rebind=False)

        # This is for the entire assembly relative to the world frame
        self._assembly.setPosition(self._assembly_transform.getTranslate())
        self._assembly.setRotation(self._assembly_transform.getRotate())

        # Take a few simulation steps to get in a relaxed state
        self._set_locked_at_zero_speed(True)

        for _ in range(20):
            self.sim.stepForward()
        self.sim.setTimeStamp(0.0)  # type: ignore

        self._set_locked_at_zero_speed(False)

    def _set_bucket_tip(self):
        # get transform for cutting vector
        observer = simulation().getObserver("Scene.excavator.Bucket.ForwardCutVector")
        body = observer.getRigidBody()  # type: ignore
        local_transform = observer.getLocalTransform()  # type: ignore

        # Store bucket body for size calculations
        self.bucket_body = body

        # rotate pi/2 about z axis.
        rot = agx.Quat(agx.PI, agx.Vec3.Z_AXIS())
        rotation_matrix = agx.AffineMatrix4x4(rot, agx.Vec3())
        new_local_transform = rotation_matrix * local_transform

        g_observer = agx.ObserverFrame("bucket_tip", body, new_local_transform)
        simulation().add(g_observer)
        return g_observer

    def get_bucket_center(self) -> agx.Vec3:
        """
        Get the center position of the bucket in world coordinates.
        Returns the center of mass position of the bucket body.
        """
        return self.bucket_body.getPosition()

    def get_bucket_center_local(self, point_world: agx.Vec3) -> agx.Vec3:
        """
        Transform a world point to bucket-local coordinates.
        Useful for checking if something is inside the bucket.
        """
        bucket_transform = self.bucket_body.getTransform()
        return bucket_transform.transformPointToLocal(point_world)

    def get_bucket_opening_direction(self) -> agx.Vec3:
        """
        Get the direction the bucket opening faces in world coordinates.
        This is useful for scooping rewards.
        """
        bucket_transform = self.bucket_body.getTransform()
        # Assume bucket opens in +X direction in local coordinates
        local_forward = agx.Vec3(1.0, 0.0, 0.0)
        # Use the rotation part of the transform to rotate the vector to world coordinates
        world_forward = bucket_transform.getRotate() * local_forward
        return world_forward

    def _setup_materials(self) -> Dict[str, agx.Material]:
        # track material already exists
        mgr = self.sim.getMaterialManager()
        track_material = mgr.getMaterial("excavator.ExcavatorTrackMaterial")
        assert track_material, "None type track material."

        return {"tool": self.tool.material, "tracks": track_material}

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


def build_scene():

    # pylint: disable=import-outside-toplevel

    import agxTerrain
    import agxRender
    from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import KOMATSU_EXCAVATOR_CFG

    # Read and set up forwarder from OpenPLX-file
    vehicle = KomatsuExcavator(KOMATSU_EXCAVATOR_CFG, simulation())
    bucket_frame = simulation().getObserverFrame("Scene.excavator.Bucket.ForwardCutVector")
    agxOSG.createVisual(bucket_frame, root(), 0.5)
    print(f"total mass: {vehicle.get_mass()} kg")

    terrain: agxTerrain.Terrain = agxTerrain.Terrain.find(simulation(), "Scene.terrain")
    success = terrain.loadLibraryMaterial("dirt_1")  # type: ignore
    print("load terrain succes:", success)

    # setup_contact_material(terrain, vehicle)

    # Fix near and far plane of camera to remove some flickering
    camera_data = application().getCameraData()
    camera_data.nearClippingPlane = 0.1
    camera_data.farClippingPlane = 5000
    application().applyCameraData(camera_data)

    application().getSceneDecorator().setBackgroundColor(agxRender.Color.LightSkyBlue().asVec4f())


if __name__ == "__main__":
    init = init_app(name="__main__", scenes=[(build_scene, "1")], autoStepping=True)

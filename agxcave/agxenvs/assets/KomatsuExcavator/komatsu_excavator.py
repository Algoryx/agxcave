# Viktor Wiberg | viktor.wiberg@algoryx.com
# Karam Daaboul | daaboul@fzi.de

from __future__ import annotations

import os
import logging
from typing import TYPE_CHECKING, List, Dict
import agx
import agxOSG
import agxVehicle

from agxPythonModules.utils.environment import simulation, application, root, init_app
from agxcave.agxenvs.assets.articulation import Articulation, EndEffector
from agxcave.agxenvs.assets.articulation import reset_bodies, reset_constraints
from agxcave.agxenvs.assets.inertial_measurement_unit import InertialMeasurementUnit
from agxcave.agxenvs.assets.signals import Signals
from agxcave.agxenvs.assets.KomatsuExcavator.control_signals import (
    boom_velocity_input,
    arm_velocity_input,
    bucket_tilt_velocity_input,
    bucket_curl_velocity_input,
    bucket_rot_velocty_input,
)


if TYPE_CHECKING:
    from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import KomatsuExcavatorCfg

logger = logging.getLogger(__name__)


class KomatsuExcavator(Articulation):

    cfg: KomatsuExcavatorCfg
    signals: Signals
    bucket_body: agx.RigidBody
    materials: Dict[str, agx.Material]
    tracks: List
    tool: EndEffector

    def __init__(self, cfg: KomatsuExcavatorCfg, sim=None):
        super().__init__(cfg, sim)

    def _initialize_impl(self):

        # Load OpenPLX scene
        model_result = application().loadOpenPlxFile(str(self.cfg.plx_model_path), root())
        self._assembly = model_result.assembly().get()

        # add signals attribute and reconfigure request
        self.signals = Signals(self.sim, model_result, self.cfg.plx_signal_interface_name)

        # Reference body for reconfiguration and bucket for convenience
        self.ref_body = self._assembly.getRigidBody(f"{self.cfg.plx_model_name}.Body")  # type: ignore
        g_observer = self._set_bucket_tip("bucket_tip")
        self.tool = EndEffector(f"{self.cfg.plx_model_name}.Bucket", "bucket_material", g_observer)
        self.tracks = self._setup_tracks()

        # Cache constraints, bodies and transforms
        self._bodies = self._collect_bodies()
        self._constraints = list(self._assembly.getConstraints())  # type: ignore

        b1 = simulation().getObserver(f"{self.cfg.plx_model_name}.Body.B1_ObserverBase")
        self.imu = InertialMeasurementUnit(b1)  # type: ignore

        if self.cfg.init_joint_pos:
            self.set_joint_positions(self.cfg.init_joint_pos)
        self.cache_body_transforms()

        signal_to_joint_name_mapping = {
            "boom_l_cyl_force_input": 'KomatsuExcavator.RightBoomPrismatic',
            "boom_r_cyl_force_input": 'KomatsuExcavator.RightBoomPrismatic',
            "arm_cyl_force_input": 'KomatsuExcavator.ArmPrismatic',
            "bucket_cyl_force_input": 'KomatsuExcavator.BucketPrismatic',
            "bucket_rot_torque_input": 'KomatsuExcavator.TiltRotHinge',
            "tilt_l_cyl_force_input": 'KomatsuExcavator.RightTiltPrismatic',
            "tilt_r_cyl_force_input": 'KomatsuExcavator.RightTiltPrismatic',
        }

        if self.cfg.joint_force_limits:
            for signal, joint_name in signal_to_joint_name_mapping.items():
                if joint_name in self.cfg.joint_force_limits:
                    force_limit = self.cfg.joint_force_limits[joint_name]
                    self.signals.send(signal, agx.Vec2(*force_limit))

        self.materials = self._setup_materials()

        if self.cfg.clean_cabin:
            self._clean_cabin()

    def reset(self):
        reset_bodies(self._bodies, self._body_transforms)
        reset_constraints(self._constraints, rebind=False)

        # This is for the entire assembly relative to the world frame
        self._assembly.setPosition(self._assembly_transform.getTranslate())
        self._assembly.setRotation(self._assembly_transform.getRotate())

        # Take a few simulation steps to get in a relaxed state
        self._set_locked_at_zero_speed(True)

        # Reset signals
        boom_velocity_input(self, 0.0)
        arm_velocity_input(self, 0.0)
        bucket_tilt_velocity_input(self, 0.0)
        bucket_curl_velocity_input(self, 0.0)
        bucket_rot_velocty_input(self, 0.0)

        for i in range(60):
            self.sim.stepForward()

        self._set_locked_at_zero_speed(False)

    def _set_bucket_tip(self, name: str):
        # get transform for cutting vector
        observer = simulation().getObserver(f"{self.cfg.plx_model_name}.Bucket.ForwardCutVector")
        body = observer.getRigidBody()  # type: ignore
        local_transform = observer.getLocalTransform()  # type: ignore

        # Store bucket body for size calculations
        self.bucket_body = body

        # rotate pi/2 about z axis.
        rot = agx.Quat(agx.PI, agx.Vec3.Z_AXIS())
        rotation_matrix = agx.AffineMatrix4x4(rot, agx.Vec3())
        new_local_transform = rotation_matrix * local_transform

        g_observer = agx.ObserverFrame(name, body, new_local_transform)
        simulation().add(g_observer)
        return g_observer

    def _setup_materials(self) -> Dict[str, agx.Material]:
        # track material already exists
        mgr = self.sim.getMaterialManager()
        track_material = mgr.getMaterial(f"{self.cfg.plx_bundle_name}.ExcavatorTrackMaterial")
        assert track_material, "None type track material."

        return {"tool": self.tool.material, "tracks": track_material}

    def configure_friction_model(self, cm: agx.ContactMaterial):
        half_mass = 0.5 * self.get_mass()
        # The body the tracks are attached to should be the reference: UnderCarriage
        uc = self._assembly.getRigidBody(f"{self.cfg.plx_model_name}.UnderCarriage")
        ref_frame = uc.getFrame()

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
            f"{self.cfg.plx_model_name}.right_track",
            f"{self.cfg.plx_model_name}.left_track",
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

    def _clean_cabin(self):
        for g in self.ref_body.getGeometries():  # type: ignore
            g_name = g.getName().lower()
            if "darkcabinparts" in g_name:
                simulation().remove(g)
            elif "window" in g_name:
                simulation().remove(g)

    #########################################################
    # API Observations
    #########################################################

    def get_bucket_position(self) -> agx.Vec3:
        """
        Get the position of the tip of the bucket in world coordinates.
        """
        return self.tool.body.getPosition()

    def get_bucket_rotation(self) -> agx.Quat:
        """
        Get the orientation of the bucket in world coordinates.
        """
        return self.tool.body.getRotation()

    def get_bucket_velocity(self) -> agx.Vec3:
        """
        Get the velocity of the tip of the bucket
        """
        return self.tool.body.getVelocity()

    def get_tip_position(self) -> agx.Vec3:
        """
        Get the position of the tip of the bucket in world coordinates.
        """
        return self.tool.tool_tip.getPosition()

    def get_tip_rotation(self) -> agx.Quat:
        """
        Get the orientation of the tip of the bucket in world coordinates.
        """
        return self.tool.tool_tip.getRotation()

    def get_joint_positions(self) -> list[float]:
        """
        Get the positions of the joints in the robot and return them as a list.
        """
        joint_positions = [
            self.signals.get_output("pos_l_boom_cyl"),  # pos_r_boom_cyl gives the same value
            self.signals.get_output("pos_arm_cyl"),
            self.signals.get_output("pos_bucket_cyl"),
            self.signals.get_output("pos_bucket_hinge"),
            self.signals.get_output("pos_bucket_l_tilt_cyl"),
        ]
        return joint_positions

    def get_joint_velocities(self) -> list[float]:
        """
        Get the velocities of the joints in the robot.
        """
        joint_velocities = [
            self.signals.get_output("vel_l_boom_cyl"),
            self.signals.get_output("vel_arm_cyl"),
            self.signals.get_output("vel_bucket_cyl"),
            self.signals.get_output("vel_bucket_hinge"),
            self.signals.get_output("vel_bucket_l_tilt_cyl"),
        ]
        return joint_velocities

    def get_bucket_curl(self) -> float:
        """
        Get the curl of the bucket.
        """
        return self.signals.get_output("pos_bucket_cyl")

    def get_bucket_curl_velocity(self) -> float:
        """

        """
        return self.signals.get_output("vel_bucket_cyl")

def build_scene():
    """
    Build a simple scene with a Komatsu Excavator and a terrain.
    NOTE: This is just for testing and debugging the excavator model and not the standard entry
    point when creating an environment.
    """

    # pylint: disable=import-outside-toplevel

    import agxRender
    from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import KOMATSU_EXCAVATOR_CFG
    from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import VIEWER_CABIN_CFG
    from agxcave.agxenvs.ui.viewer import Viewer

    # remove cabin walls and windows for better visibility
    KOMATSU_EXCAVATOR_CFG.clean_cabin = True

    # Read and set up forwarder from OpenPLX-file
    vehicle = KomatsuExcavator(KOMATSU_EXCAVATOR_CFG, simulation())
    print(f"total mass: {vehicle.get_mass()} kg")

    from agxcave.agxenvs.terrains.terrain_model import TerrainModel
    from agxcave.agxenvs.terrains.terrain_model_cfg import TerrainModelCfg

    terrain = TerrainModel(TerrainModelCfg(), root(), simulation())
    terrain.reset()

    # visualize the body frame. Helps to find the camera settings
    main_body = simulation().getRigidBody(f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.Body")
    agxOSG.createAxes(main_body, agx.AffineMatrix4x4(), root(), 2)

    Viewer(VIEWER_CABIN_CFG)
    # ---------- Example/test force/torque control inputs using sine functions ----------

    from agxPythonModules.utils.callbacks import StepEventCallback as sec
    import math
    from agxcave.agxenvs.assets.KomatsuExcavator.control_signals import (
        boom_force_input,
        arm_force_input,
        bucket_curl_force_input,
        bucket_rot_torque_input,
        bucket_tilt_force_input,
    )

    def sine_source(sink, vehicle, amp=1.0, period=5.0, phase=0.0):
        omega = math.tau / period
        return lambda t, A=amp, omega=omega, phi=phase: sink(vehicle, A * math.sin(omega * t + phi))

    boom_cb        = sine_source(boom_force_input,         vehicle, amp=1e5,  period=5.0)
    arm_cb         = sine_source(arm_force_input,          vehicle, amp=-1e4, period=5.0)
    bucket_curl_cb = sine_source(bucket_curl_force_input,  vehicle, amp=1e3,  period=5.0)
    bucket_rot_cb  = sine_source(bucket_rot_torque_input,  vehicle, amp=1e2,  period=1.0)
    bucket_tilt_cb = sine_source(bucket_tilt_force_input,  vehicle, amp=1e3,  period=3.0)


    # sec.preCallback(boom_cb)
    # sec.preCallback(arm_cb)
    # sec.preCallback(bucket_curl_cb)
    sec.preCallback(bucket_rot_cb)
    # sec.preCallback(bucket_tilt_cb)

    # --------- Test height scanner ----------------------
    from agxcave.agxenvs.sensors import HeightScanner, HeightScannerCfg
    hs_cfg = HeightScannerCfg(frame_name='bucket_tip',
                              size=(3.0, 0.0),
                              shape=(5, 1),
                              debug_vis=True)
    scanner = HeightScanner(hs_cfg)

    def _cb(_t):
        _ = scanner.data
        return False

    sec.postCallback(_cb)

    # Fix near and far plane of camera to remove some flickering
    camera_data = application().getCameraData()
    camera_data.eye = agx.Vec3(20.8527, 0.6231, 5.6902)
    camera_data.center = agx.Vec3(0.4578, 1.3170, 3.4971)
    camera_data.up = agx.Vec3(-0.1073, -0.0106, 0.9942)
    camera_data.nearClippingPlane = 0.1
    camera_data.farClippingPlane = 5000
    application().applyCameraData(camera_data)

    application().getSceneDecorator().setBackgroundColor(agxRender.Color.LightSkyBlue().asVec4f())


if __name__ == "__main__":
    init = init_app(name="__main__", scenes=[(build_scene, "1")], autoStepping=True)

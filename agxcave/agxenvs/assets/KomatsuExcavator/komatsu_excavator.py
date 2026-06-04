# Viktor Wiberg | viktor.wiberg@algoryx.com
# Karam Daaboul | daaboul@fzi.de

from __future__ import annotations

import os
import math
import logging
from typing import TYPE_CHECKING
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from numpy.polynomial import polynomial as poly

import agx
import agxIO
import agxOSG
import agxModel
import agxControl
import agxVehicle
import agxOpenPLX

from agxPythonModules.utils.environment import simulation, application, root
from agxcave.agxenvs.assets.articulation import Articulation, EndEffector
from agxcave.agxenvs.assets.articulation import reset_bodies, reset_constraints
from agxcave.agxenvs.assets.inertial_measurement_unit import InertialMeasurementUnit
from agxcave.agxenvs.control import JointInterface


if TYPE_CHECKING:
    from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import KomatsuExcavatorCfg
    from agxcave.agxenvs.scene.interactive_scene import InteractiveScene

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Kinematics:
    position: Callable[[float], float]
    velocity: Callable[[float, float], float]


class KomatsuExcavator(Articulation):
    cfg: KomatsuExcavatorCfg
    joint_interface: JointInterface
    bucket_body: agx.RigidBody
    materials: dict[str, agx.Material]
    tracks: list
    lateral_track_distance: float
    tool: EndEffector

    def __init__(self, cfg: KomatsuExcavatorCfg):
        super().__init__(cfg)

    def _initialize_impl(self):
        self._register_asset_file_paths()  # Let's agx find textures in added path

        # Load OpenPLX scene
        opt_params = agxOpenPLX.OptParams().withModelName(self.cfg.plx_model_name).withSignalQueues()
        self._openplx_result = application().loadOpenPlxFile(str(self.cfg.plx_cfg.model_path), root(), opt_params)
        self._assembly = self._openplx_result.assembly().get()  # type: ignore

        # Joint interface handles all the actuated joints and their signals
        self.joint_interface = JointInterface(self)

        # Reference body for reconfiguration and bucket for convenience
        self.ref_body = self._assembly.getRigidBody(f"{self.cfg.plx_model_name}.Body")  # type: ignore
        g_observer: agx.ObserverFrame = simulation().getObserver(
            f"{self.cfg.plx_model_name}.Bucket.G_ObserverBucketEdge"
        )  # type: ignore
        self.tool = EndEffector(f"{self.cfg.plx_model_name}.Bucket", "bucket_material", g_observer)
        self.tracks = self._setup_tracks()
        self.track_width = self._resolve_lateral_track_distance()
        self.steering_info = self._set_steering_info(self.track_width)
        self.kinematic_chain = self._create_chain()

        # Cache constraints, bodies and transforms
        self._bodies = self._collect_bodies()
        self._constraints = self._collect_constraints()

        b1 = simulation().getObserver(f"{self.cfg.plx_model_name}.Body.B1_ObserverBase")
        self.imu = InertialMeasurementUnit(b1)  # type: ignore

        if self.cfg.init_state.joint_pos is not None:
            self.set_joint_positions(
                self.cfg.init_state.joint_pos,
                rebind=self.cfg.init_state.rebind,
            )
        self.set_root_pose(self.cfg.init_state.pos, self.cfg.init_state.rot)

        self.cache_body_transforms()

        self.materials = self._setup_materials()

        if self.cfg.clean_cabin:
            self._clean_cabin()

    def set_joint_position_target(self, target: dict[str, float]) -> None:
        if self._needs_kinematic_mapping():
            kin_map = self.kinematics_map()
            mapped = {}
            for name, tar in target.items():
                kine = kin_map.get(name)
                if kine is not None:
                    mapped[self.cfg.hinge_to_prismatic[name]] = kine.position(tar)
                else:
                    mapped[name] = tar
            target = mapped

        return super().set_joint_position_target(target)

    def set_joint_velocity_target(self, target: dict[str, float]) -> None:
        if self._needs_kinematic_mapping():
            kin_map = self.kinematics_map()
            mapped = {}
            for name, tar in target.items():
                kine = kin_map.get(name)
                if kine is not None:
                    theta = self.joint_interface.position(name)
                    mapped[self.cfg.hinge_to_prismatic[name]] = kine.velocity(theta, tar)
                else:
                    mapped[name] = tar
            target = mapped

        return super().set_joint_velocity_target(target)

    def _needs_kinematic_mapping(self) -> bool:
        return self.cfg.plx_model_name == "PrismaticVelocityExcavator" and self.cfg.use_kinematic_mapping

    @cached_property
    def _kinematics_map(self) -> dict[str, Kinematics]:
        assert self.cfg.kinematics_poly_coeffs is not None

        polys = {name: poly.Polynomial(coeffs) for name, coeffs in self.cfg.kinematics_poly_coeffs.items()}
        dpolys = {name: p.deriv(1) for name, p in polys.items()}

        def pos_fun(p: poly.Polynomial) -> Callable[[float], float]:
            return lambda th, p=p: float(p(th))

        def vel_fun(dp: poly.Polynomial) -> Callable[[float, float], float]:
            return lambda th, th_dot, dp=dp: float(dp(th) * th_dot)

        return {name: Kinematics(position=pos_fun(polys[name]), velocity=vel_fun(dpolys[name])) for name in polys}

    def kinematics_map(self) -> dict[str, Kinematics]:
        return self._kinematics_map

    def reset(self):
        reset_bodies(self._bodies, self._body_transforms)
        reset_constraints(self._constraints, rebind=False)

        # This is for the entire assembly relative to the world frame
        self._assembly.setPosition(self._assembly_transform.getTranslate())
        self._assembly.setRotation(self._assembly_transform.getRotate())

        # Take a few simulation steps to get in a relaxed state
        self._set_locked_at_zero_speed(True)

        # Reset signals
        self.joint_interface.set_velocity_target(dict.fromkeys(self.joint_interface.controllers, 0.0))

        for _ in range(60):
            self.sim.stepForward()

        self._set_locked_at_zero_speed(False)

    def apply_vehicle_command(self, cmd: dict[str, float]) -> None:
        speed = cmd.get("speed", 0.0)
        steering = cmd.get("steering", 0.0)

        # Simple differential drive
        v_l = speed + steering * 0.5 * self.track_width
        v_r = speed - steering * 0.5 * self.track_width

        self.joint_interface.signals.send("track_left_velocity_input", v_l)
        self.joint_interface.signals.send("track_right_velocity_input", v_r)

    def _register_asset_file_paths(self) -> None:
        """Register AGX search path needed by the .agx to load textures."""
        file_paths = agxIO.Environment.instance().getFilePath()
        asset_dir = self.cfg.plx_cfg.model_path.parent.parent
        file_paths.addFilePath(str(asset_dir))

    def _setup_materials(self) -> dict[str, agx.Material]:
        # Get track material from the first node of the first track.
        # This is more robust than looking it up by name in the material manager,
        # which is sensitive to AGX/OpenPLX version-specific naming conventions.
        first_node = self.tracks[0].nodes().begin().get()
        track_material = first_node.getRigidBody().getGeometries()[0].getMaterial()
        assert track_material, "None type track material."

        return {"tool": self.tool.material, "tracks": track_material}

    def _resolve_lateral_track_distance(self) -> float:
        """Resolve center-to-track-middle from roller positions in undercarriage frame."""
        uc = self._assembly.getRigidBody(f"{self.cfg.plx_model_name}.UnderCarriage")
        if uc is None:
            raise RuntimeError("Failed to resolve undercarriage body for track distance.")

        right_roller = self._assembly.getRigidBody(f"{self.cfg.plx_model_name}.RightRoller4")
        left_roller = self._assembly.getRigidBody(f"{self.cfg.plx_model_name}.LeftRoller4")

        frame = uc.getFrame()  # type: ignore
        right_local = frame.transformPointToLocal(right_roller.getPosition())  # type: ignore
        left_local = frame.transformPointToLocal(left_roller.getPosition())  # type: ignore
        return (right_local - left_local).x()

    def _set_steering_info(
        self,
        track_to_track_m: float,
    ) -> agxVehicle.TrackedVehicleSteeringInformation:
        under_carriage: agx.RigidBody | None = simulation().getRigidBody(f"{self.cfg.plx_model_name}.UnderCarriage")  # type: ignore
        assert under_carriage is not None

        pp_frame = agx.Frame()
        pp_frame.setLocalRotate(agx.Quat())

        return agxVehicle.TrackedVehicleSteeringInformation(
            under_carriage,
            pp_frame,
            track_to_track_m,
        )

    def _create_chain(self) -> agxModel.SerialKinematicChain:
        sim = simulation()
        under_carriage = sim.getRigidBody(f"{self.cfg.plx_model_name}.UnderCarriage")
        plate = sim.getRigidBody(f"{self.cfg.plx_model_name}.TiltRotAttachmentPlate")
        teeth = sim.getObserverFrame(f"{self.cfg.plx_model_name}.Bucket.G_ObserverBucketEdge")
        last_link = sim.getRigidBody(f"{self.cfg.plx_model_name}.Bucket")

        assert all([under_carriage, plate, teeth, last_link]), "unable to find all object to create chain"

        teeth_world_transform = teeth.getFrame().getMatrix()  # type: ignore
        last_link_world_transform = last_link.getFrame().getMatrix()  # type: ignore
        last_link_inv = last_link_world_transform.inverse()
        offset = teeth_world_transform * last_link_inv

        return agxModel.SerialKinematicChain(sim, under_carriage, last_link, offset)

    def _setup_tracks(self):
        """
        Replaces the track geometries with obj and returns the tracks
        """
        sim = simulation()
        track_ids = [
            f"{self.cfg.plx_model_name}.right_track",
            f"{self.cfg.plx_model_name}.left_track",
        ]
        tracks = [agxVehicle.Track.find(sim, tid) for tid in track_ids]

        if not application().getEnableOSGRenderer():
            print("Skipping track visuals - no OSG Renderer")
            return tracks

        # [0.001].scale in the name scales the obj mesh
        shoe_visual_data = agxOSG.readNodeFile(
            os.path.join(os.path.dirname(__file__), "excavator_shoe.obj.[0.001].scale"),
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
                if old_gn:
                    old_gn.removeFromParents()
                else:
                    logger.warning(f"SKIPPING REMOVAL: findGeometryNode of {geom} returned {old_gn}")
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

    def get_bucket_carry_angle_deg(self, reference_angle_deg: float = -120.0) -> float:
        """
        Get the bucket carry angle in world coordinates, in degrees.

        This is the world-frame angle of the bucket opening as a load-carrying
        container:
        - `0` means the bucket opening is level/horizontal.
        - Positive values mean the bucket is overcurled backward, which is
          better for retaining material.
        - Negative values mean the bucket is tipped forward.

        `reference_angle_deg` is subtracted from the raw carry-plane angle
        before normalization to `[-180, 180]`. Use this to calibrate a known
        bucket pose, e.g. pass the measured angle of a level bucket if you want
        that pose to map to `0`.
        """
        rot = self.get_tip_rotation()
        opening_dir = rot * agx.Vec3(1.0, 0.0, 0.0)
        lateral_axis = rot * agx.Vec3(0.0, 1.0, 0.0)
        world_up = agx.Vec3(0.0, 0.0, 1.0)

        # Build the level reference direction in the bucket carry plane.
        level_dir = world_up.cross(lateral_axis)
        level_norm = level_dir.length()
        if level_norm < 1e-8:
            return 0.0
        level_dir /= level_norm

        dot = max(-1.0, min(1.0, opening_dir * level_dir))
        det = lateral_axis * level_dir.cross(opening_dir)
        raw_angle_deg = math.degrees(math.atan2(det, dot))
        angle_deg = raw_angle_deg - reference_angle_deg
        return ((angle_deg + 180.0) % 360.0) - 180.0

    def get_bucket_curl(self) -> float:
        """
        Get the curl of the bucket.
        """
        return self.joint_interface.position("bucket_curl_hinge_joint")

    def get_bucket_curl_velocity(self) -> float:
        """
        Get the curl speed of the bucket.
        """
        return self.joint_interface.signals.get_output("vel_bucket_cyl")

    def get_elevation(self) -> float:
        """
        Get approximate elevation of the vehicle,
        """
        approximate_IMU_height = 1.4859372405066245
        return self.imu.get_position().z() - approximate_IMU_height


def create_track_friction_model(
    scene: InteractiveScene,
    asset_name: str,
    ref_body_name: str,
    primary_direction: tuple[float, float, float] = (0.0, 1.0, 0.0),
    mass_scale: float = 0.5,
    solve_type: agx.FrictionModel = agx.FrictionModel.DIRECT,
    scale_with_depth: bool = False,
) -> agx.ConstantNormalForceOrientedBoxFrictionModel:
    asset = scene.assets.get(asset_name)
    if not isinstance(asset, KomatsuExcavator):
        raise TypeError(f"Expected KomatsuExcavator, got {type(asset).__name__}")

    body = asset.assembly.getRigidBody(f"{asset.cfg.plx_model_name}.{ref_body_name}")
    if body is None:
        raise RuntimeError(f"Rigid body {ref_body_name!r} not found on {asset_name!r}")

    return agx.ConstantNormalForceOrientedBoxFrictionModel(
        mass_scale * asset.get_mass(),
        body.getFrame(),  # type: ignore[arg-type]
        agx.Vec3(*primary_direction),
        solve_type,
        scale_with_depth,
    )

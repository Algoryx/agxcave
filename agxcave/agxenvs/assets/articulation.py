from __future__ import annotations

import logging
from typing import TYPE_CHECKING, override

import agx
import agxIO
import agxModel
import agxSDK
import agxSensor
import agxVehicle
import agxPowerLine
import agxOpenPLX

from agxPythonModules.agxRender.environment import simulation
from agxcave.agxenvs.assets.asset_base import AssetBase
from agxcave.agxenvs.relaxation_cfg import RelaxedBodyCfg
from agxcave.agxenvs.relaxation import ResetRelaxationStatus, velocity_status_for_bodies
from agxcave.agxenvs.control import JointInterface

from agxcave.agxenvs.utils.openplx import get_agx_name
from .kinematic_chain import KinematicChain

if TYPE_CHECKING:
    from .articulation_cfg import ArticulationCfg

logger = logging.getLogger(__name__)


class Articulation(AssetBase):
    """
    Base for any multi-body AGX asset (Cart, Robot, …).

    Subclasses add model-specific components in _initialize_model_components().
    The base then collects the final assembly members and captures the reset baseline.
    Override _capture_additional_reset_state() and _reset_internal_state() for
    state outside the assembly, such as powerline shafts.
    """

    cfg: ArticulationCfg
    ref_body: agx.RigidBody
    joint_interface: JointInterface
    _assembly: agxSDK.Assembly
    _openplx_result: agxOpenPLX.LoadResult | None
    _constraints: list[agx.Constraint]
    _bodies: list[agx.RigidBody]
    _materials: dict[str, agx.Material]
    _body_transforms: list
    _assembly_transform: agx.AffineMatrix4x4
    _kinematic_chains: dict[str, KinematicChain]

    def __init__(self, cfg: ArticulationCfg):
        super().__init__(cfg)

    @property
    def model_name(self) -> str:
        return self.cfg.plx_cfg.model_name

    @override
    def _initialize_impl(self) -> None:
        cfg = self.cfg
        self._register_asset_file_paths()  # Let's agx find textures in added path

        # Load OpenPLX scene
        openplx_load = cfg.plx_cfg.class_type(cfg.plx_cfg)
        self._openplx_result, self._assembly = openplx_load.load()

        # We need to know which geometries to add to the sensor environment.
        self._visual_geometry_uuids = [
            geometry.getUuid() for geometry in self._openplx_result.toAgxVisualsMapper().getAddedVisualGeometries()
        ]

        # Joint interface handles all the actuated joints and their signals
        self.joint_interface = JointInterface(self)

        self._kinematic_chains = {
            name: KinematicChain(self, chain_cfg) for name, chain_cfg in cfg.kinematic_chains.items()
        }

        ref_body = self._assembly.getRigidBody(get_agx_name(self.openplx_result, cfg.reference_body_name))
        if ref_body is None:
            raise RuntimeError(f"Reference body {self.model_name}.{cfg.reference_body_name!s} not found.")
        self.ref_body = ref_body

        # class for transforming constrained bodies according to joint angles
        self._rr = agxModel.ReconfigureRequest()

        if self.cfg.init_state.joint_pos is not None:
            self.set_joint_positions(
                self.cfg.init_state.joint_pos,
                rebind=self.cfg.init_state.rebind,
            )
        self.set_root_pose(self.cfg.init_state.pos, self.cfg.init_state.rot)
        # Controllers capture reset targets at construction, so resync them after init joints are applied.
        self.joint_interface.reset()

        self._merged_body: agx.MergedBody | None = None

        self._initialize_model_components()
        self._refresh_cached_members()
        self._capture_additional_reset_state()

    def _initialize_model_components(self) -> None:
        """Add model-specific components after the configured initial pose is applied.

        The assembly, reference body, joint interface, and kinematic chains are ready.
        Add reset-relevant bodies and constraints to the assembly. Member, material,
        and reset-transform caches are collected after this hook returns.
        """

    def _capture_additional_reset_state(self) -> None:
        """Capture state outside the assembly after all member and reset caches are ready.

        Pair this with _reset_internal_state() to restore that state on reset.
        """

    def set_joint_position_target(self, target: dict[str, float]) -> None:
        self.joint_interface.set_position_target(target)

    def set_joint_velocity_target(self, target: dict[str, float]) -> None:
        self.joint_interface.set_velocity_target(target)

    def set_joint_effort_target(self, target: dict[str, float]) -> None:
        self.joint_interface.set_effort_target(target)

    @property
    def openplx_result(self) -> agxOpenPLX.LoadResult:
        if self._openplx_result is None:
            raise RuntimeError("The articulation has been closed.")
        return self._openplx_result

    @property
    def assembly(self) -> agxSDK.Assembly:
        return self._assembly

    @property
    def kinematic_chains(self) -> dict[str, KinematicChain]:
        """Named kinematic chains configured for this articulation."""
        return self._kinematic_chains

    def get_rigid_body(self, name: str) -> agx.RigidBody:
        """
        Returns the rigid body with name relative to articulation
        throws if body cannot be found
        """
        full_name = get_agx_name(self.openplx_result, name)
        body: agx.RigidBody | None = self._assembly.getRigidBody(full_name)
        if body is None:
            raise RuntimeError(f"Rigid body {self.model_name}.{name!s} not found in assembly.")
        return body

    def get_observer_frame(self, name: str) -> agx.ObserverFrame:
        full_name = get_agx_name(self.openplx_result, name)
        observer: agx.ObserverFrame | None = self._assembly.getObserverFrame(full_name)
        if observer is None:
            raise RuntimeError(f"Observer frame {self.model_name}.{name!s} not found in assembly.")
        return observer

    @override
    def get_material(self, name: str) -> agx.Material:
        return self._materials[name]

    @override
    def _create_visual(self):
        pass

    @override
    def _add_collision_geometries_to_sensor_environment(self) -> None:
        environment = agxSensor.Environment.getOrCreate(self.sim)
        for body in self._bodies:
            for geometry in body.getGeometries():
                # Only add collision geometries.
                if geometry.getEnableCollisions() and geometry.getUuid() not in self._visual_geometry_uuids:
                    environment.add(geometry)

    @override
    def reset(self):
        reset_bodies(self._bodies, self._body_transforms)
        reset_hinge_angle_history(self._constraints)

        self._assembly.setPosition(self._assembly_transform.getTranslate())
        self._assembly.setRotation(self._assembly_transform.getRotate())

        # Before the controllers, which lock their joints at the angles they read on reset
        self._reset_internal_state()
        self.joint_interface.reset()

    def _reset_internal_state(self) -> None:
        """Restore asset-specific simulation state that is not a body or constraint of the assembly.

        Called by reset() after the bodies and constraint angles are restored, and before the joint controllers are
        reset. Override it for state such as powerline shafts. The default does nothing.
        """

    @override
    def close(self) -> None:
        self.joint_interface.close()
        # Python owners can outlive close (for example in exception tracebacks).
        # Release the native scene without waiting for cyclic garbage collection.
        self._openplx_result = None
        super().close()

    @override
    def prepare_reset_relaxation(self) -> None:
        if self.cfg.lock_motors_during_relaxation:
            self._set_locked_at_zero_speed(True)

    @override
    def reset_relaxation_status(self) -> ResetRelaxationStatus:
        body_cfgs = self.cfg.relaxation.bodies or (RelaxedBodyCfg(body=self.cfg.reference_body_name),)
        return velocity_status_for_bodies(
            name=self.cfg.name or self.cfg.reference_body_name,
            body_cfgs=body_cfgs,
            bodies=tuple(self.get_rigid_body(body_cfg.body) for body_cfg in body_cfgs),
        )

    @override
    def finalize_reset_relaxation(self) -> None:
        if self.cfg.lock_motors_during_relaxation:
            self._set_locked_at_zero_speed(False)

    @override
    def on_simulation_time_changed(self, time_shift: float) -> None:
        self.joint_interface.on_simulation_time_changed(time_shift)

    def set_root_pose(
        self,
        pos: tuple[float, float, float],
        rot: tuple[float, float, float, float],
    ) -> None:
        agx_pos = agx.Vec3(*pos)
        agx_rot = agx.Quat(*rot)

        self._assembly.setRotation(agx_rot)
        self._assembly.setPosition(agx_pos)

    def set_root_velocity(
        self,
        lin_vel: tuple[float, float, float],
        ang_vel: tuple[float, float, float],
    ) -> None:
        agx_lin_vel = agx.Vec3(*lin_vel)
        agx_ang_vel = agx.Vec3(*ang_vel)
        for body in self._bodies:
            body.setVelocity(agx_lin_vel)
            body.setAngularVelocity(agx_ang_vel)

    def set_joint_positions(
        self,
        joint_positions: dict[str, float],
        rebind: bool = False,
    ) -> None:
        """
        Set joint positions by reconfiguring the AGX assembly.

        Parameters
        ----------
        joint_positions:
            Mapping from joint name to target position (units depend on joint type).
        prefer:
            When a joint has both hinge and prismatic actuators, choose which set to use.
            Falls back to the other type if the preferred one is missing.
        """

        pos_vec = agxModel.ConstraintPositionVector()

        for jname, target_position in joint_positions.items():
            joint = self.joint_interface.joints[jname]
            c_pos = agxModel.ConstraintPosition(
                joint.constraints.main,
                joint.affine.inv_map_position(target_position),
            )
            pos_vec.append(c_pos)

        # Wrap the assembly in a Collection
        col = agxSDK.Collection()
        col.add(self._assembly)

        try:
            # Compute transforms
            tf_vec = agxModel.BodyTransformVector()
            ok = self._rr.computeTransforms(col, self.ref_body, pos_vec, tf_vec)
            if not ok:
                raise RuntimeError("AGX Reconfiguration failed in computeTransforms")

            # Apply to the simulation
            self._rr.applyTransforms(col, pos_vec, tf_vec)

            if rebind:
                for cp in pos_vec:
                    cp.constraint.rebind()
        finally:
            col.remove(self._assembly)

    def get_mass(self) -> float:
        mass = 0
        for body in self._bodies:
            mass += body.getMassProperties().getMass()

        return mass

    def create_and_add_merged_body(self):
        """
        Creates a agx::MergedBody and adds all the bodies in the self._bodies list to it.
        """
        # assume that all bodies already as been added to the merged body.
        # Re-adding it to the simulation will make the merged body active again
        if self._merged_body is not None:
            simulation().add(self._merged_body)
        # A merged body has not been created yet. Make sure to add all the bodies in the
        # articulation to a merged body that is merged with the parent body
        else:
            self._merged_body = agx.MergedBody()

            pb = self._bodies[0]
            for rb in self._bodies[1:]:
                # bodies can already be in a merged body. For example tracks. How should that be
                # handled? for now only ignore
                if agx.MergedBody.get(rb) is None:
                    assert self._merged_body.add(agx.MergedBodyEmptyEdgeInteraction(rb, pb))

            simulation().add(self._merged_body)

    def remove_merged_body(self):
        if self._merged_body is not None:
            simulation().remove(self._merged_body)

    @property
    def joint_names(self):
        return self.cfg.joint_names

    @property
    def num_joints(self):
        return len(self.cfg.joint_names)

    def _cache_body_transforms(self) -> None:
        if not self._is_initializing:
            raise RuntimeError(
                "_cache_body_transforms() may only be called while an asset is being initialized. "
                "Recaching after init changes the reset baseline and can e.g. accumulate relaxation drift etc."
            )
        self._body_transforms = [rb.getLocalTransform() for rb in self._bodies]
        self._assembly_transform = self._assembly.getFrame().getMatrix()

    def _refresh_cached_members(self) -> None:
        """Collect final assembly members, materials, and reset transforms during initialization."""
        if not self._is_initializing:
            raise RuntimeError("_refresh_cached_members() may only be called while an asset is being initialized.")
        self._bodies = self._collect_bodies()
        self._constraints = self._collect_constraints()
        self._materials = self._collect_materials()
        self._cache_body_transforms()

    def _collect_bodies(self) -> list[agx.RigidBody]:
        """
        Utility method for collecting all the bodies in the self._assembly
        """
        bodies = []

        def _recursive_add_rigid_bodies_in_assembly(assembly, bodies):
            bodies.extend(assembly.getRigidBodies())
            for a in assembly.getAssemblies():
                _recursive_add_rigid_bodies_in_assembly(a, bodies)

        _recursive_add_rigid_bodies_in_assembly(self._assembly, bodies)

        return bodies

    def _collect_constraints(self) -> list[agx.Constraint]:
        """
        Utility method for collecting all the constraints in the self._assembly
        """
        constraints = []

        def _recursive_add_constraints_in_assembly(assembly, constraints):
            constraints.extend(assembly.getConstraints())
            for a in assembly.getAssemblies():
                _recursive_add_constraints_in_assembly(a, constraints)

        _recursive_add_constraints_in_assembly(self._assembly, constraints)

        return constraints

    def _collect_tracks(self) -> list[agxVehicle.Track]:
        """
        Utility method for collecting all tracks in the simulation.
        """
        tracks = agxVehicle.Track.findAll(self.sim)
        return [tracks[i] for i in range(len(tracks))]

    def _collect_materials(self) -> dict[str, agx.Material]:
        """
        Utility method for collecting all unique materials in the self._assembly
        """
        ms = {}

        def _it_and_add_geom(rb):
            for g in rb.getGeometries():
                mat = g.getMaterial()
                if mat is None:
                    continue
                if mat.getName() not in ms:
                    ms[mat.getName()] = mat

        def _it_rbs(a):
            for rb in a.getRigidBodies():
                _it_and_add_geom(rb)

        def _add_all_unique_materials_in_assembly(assembly):
            _it_rbs(assembly)
            for a in assembly.getAssemblies():
                _add_all_unique_materials_in_assembly(a)

        _add_all_unique_materials_in_assembly(self._assembly)

        return ms

    def _set_locked_at_zero_speed(self, enabled: bool):
        for constraint in self._constraints:
            spec = constraint.asPrismatic() or constraint.asHinge()
            if spec is None:
                continue
            spec.getMotor1D().setLockedAtZeroSpeed(enabled)

    def _register_asset_file_paths(self) -> None:
        """Register AGX search path needed by the .agx to load textures."""
        file_paths = agxIO.Environment.instance().getFilePath()
        asset_dir = self.cfg.plx_cfg.model_path.parent.parent
        file_paths.addFilePath(str(asset_dir))


def reset_bodies(rbs: list[agx.RigidBody], ts: list[agx.AffineMatrix4x4]):
    for rb, t in zip(rbs, ts):
        rb.setLocalTransform(t)
        rb.setVelocity(agx.Vec3())
        rb.setAngularVelocity(agx.Vec3())
    return rbs, ts


def reset_hinge_angle_history(constraints: list[agx.Constraint]):
    """Clear the rotation history of every rotational 1-DOF constraint.

    Covers hinges as well as other 1-DOF constraints with a rotational angle, such as the ranges and actuators that
    OpenPLX creates as separate constraints on a hinge. Otherwise those keep counting the turns of earlier episodes.
    """
    for c in constraints:
        one_dof = c.asConstraint1DOF()
        if one_dof is None:
            continue
        angle = agx.RotationalAngle.safeCast(one_dof.getAttachmentPair().getAngle(0))
        if angle is None:
            # Translational, e.g. a prismatic: no turns to count
            continue

        # Both windingNumber together with lastAngle keeps the history of how the constraint
        # has been rotated before. Needs to reset them both. And transform then updates
        # the angle value.
        angle.setWindingNumber(0)
        angle.setLastAngle(0)
        one_dof.getAttachmentPair().transform()
    return constraints


def reset_powerline(
    powerline: agxPowerLine.PowerLine,
    shaft_transforms: dict[str, agx.AffineMatrix4x4] | None = None,
):
    """Zero the velocity of every powerline body, and restore the transforms in shaft_transforms, by body name.

    A shaft's rotation matters where the powerline couples it to a joint angle, e.g. through a hinge actuator.
    Use powerline_shaft_transforms() to record the transforms to restore.
    """
    for u in powerline.getUnits():
        for i in range(u.getNumActiveDimensions()):
            d = u.getActiveDimension(i)
            rb = d.getOrReserveBody()
            if shaft_transforms is not None and rb.getName() in shaft_transforms:
                rb.setLocalTransform(shaft_transforms[rb.getName()])
            rb.setAngularVelocity(agx.Vec3())
            rb.setVelocity(agx.Vec3())
    return powerline


def powerline_shaft_transforms(
    powerline: agxPowerLine.PowerLine, exclude: list[agx.RigidBody]
) -> dict[str, agx.AffineMatrix4x4]:
    """The current transforms of the powerline's bodies, by body name, except those in exclude.
    Pass the articulation's own bodies as exclude: reset_bodies already restores those.
    """
    excluded_names = {rb.getName() for rb in exclude}
    transforms = {}
    for u in powerline.getUnits():
        for i in range(u.getNumActiveDimensions()):
            rb = u.getActiveDimension(i).getOrReserveBody()
            if rb.getName() not in excluded_names:
                transforms[rb.getName()] = rb.getLocalTransform()
    return transforms

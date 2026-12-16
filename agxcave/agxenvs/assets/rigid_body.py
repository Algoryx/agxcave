from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, override

import agx
import agxCollide
import agxRender
import agxSDK
import agxSensor
import agxUtil
from agxPythonModules.agxRender.environment import simulation

from agxcave.agxenvs.assets.asset_base import AssetBase
from agxcave.agxenvs.relaxation import ResetRelaxationStatus, velocity_status_for_bodies
from agxcave.agxenvs.relaxation_cfg import RelaxedBodyCfg
from agxcave.agxenvs.scene.materials.material import apply_material
from agxcave.agxenvs.utils.configclass import MISSING
from agxcave.agxenvs.utils.openplx import get_agx_name

if TYPE_CHECKING:
    from .rigid_body_cfg import (
        BoxRigidBodyCfg,
        CapsuleRigidBodyCfg,
        CylinderRigidBodyCfg,
        MeshRigidBodyCfg,
        OpenPlxRigidBodyCfg,
        RigidBodyCfg,
        SphereRigidBodyCfg,
    )


class RigidBody(AssetBase, ABC):
    """Rigid body asset backed by a single agx.RigidBody."""

    cfg: RigidBodyCfg
    _body: agx.RigidBody
    _mat: agx.Material
    _spawn_transform: agx.AffineMatrix4x4

    @override
    def _initialize_impl(self) -> None:
        body = agx.RigidBody(self._build_geometry())
        self._initialize_body(body)
        simulation().add(self._body)

    def _initialize_body(self, body: agx.RigidBody) -> None:
        mm: agxSDK.MaterialManager = simulation().getMaterialManager()
        material = mm.getMaterial(self.cfg.material_name)
        if material is None:
            # Register it so later assets with the same material name share it, and
            # contact materials configured for one of them apply to all.
            material = agx.Material(self.cfg.material_name)
            mm.add(material)
        self._mat = material
        if self.cfg.density is not None:
            self._mat.getBulkMaterial().setDensity(self.cfg.density)

        if self.cfg.name is not None:
            body.setName(self.cfg.name)

        self._spawn_transform = self._get_spawn_transform()
        body.setTransform(self._spawn_transform)
        self._apply_motion_control(body)

        body.setVelocity(agx.Vec3(*self.cfg.init_state.lin_vel))
        body.setAngularVelocity(agx.Vec3(*self.cfg.init_state.ang_vel))
        apply_material(self._mat, body)

        if not self.cfg.enable_collisions:
            for geometry in body.getGeometries():
                geometry.setEnableCollisions(False)

        self._body = body

    @abstractmethod
    def _build_geometry(self) -> agxCollide.Geometry:
        """Build the geometry for programmatically defined rigid bodies."""
        raise NotImplementedError

    def _apply_motion_control(self, body: agx.RigidBody) -> None:
        mode = self.cfg.motion_control
        if mode == "static":
            body.setMotionControl(agx.RigidBody.STATIC)
        elif mode == "kinematics":
            body.setMotionControl(agx.RigidBody.KINEMATICS)
        else:
            body.setMotionControl(agx.RigidBody.DYNAMICS)

    @override
    def _create_visual(self) -> None:
        if not self.cfg.visible:
            return
        visual = agxRender.createVisual(self._body)
        r, g, b = self.cfg.color

        if self.cfg.texture_file:
            agxRender.setBaseColor(visual, agx.Vec4f(1.0, 1.0, 1.0, 1.0))
            scale_u, scale_v = self.cfg.texture_scale
            agxRender.setBaseColorTexturePath(visual, str(self.cfg.texture_file))
            agxRender.setTextureScale(visual, scale_u, scale_v)
        else:
            agxRender.setBaseColor(visual, agx.Vec4f(r, g, b, 1.0))

        if self.cfg.cm_frame_visual:
            agxRender.createAxes(self._body.getFrame(), self._body.getCmFrame().getLocalMatrix(), 1)

    @override
    def add_to_sensor_environment(self, environment: agxSensor.Environment) -> None:
        for geometry in self._body.getGeometries():
            # Only add collision geometries.
            if geometry.getEnableCollisions():
                environment.add(geometry)

    @override
    def get_material(self, name: str) -> agx.Material:
        if name != self.cfg.material_name:
            raise KeyError(name)
        return self._mat

    def set_root_pose(
        self,
        pos: tuple[float, float, float],
        rot: tuple[float, float, float, float],
    ) -> None:
        """Set the body-frame pose in world coordinates."""
        agx_pos = agx.Vec3(*pos)
        agx_rot = agx.Quat(*rot)
        self._body.setRotation(agx_rot)
        self._body.setPosition(agx_pos)

    def save_spawn_pose(self) -> None:
        """Use the current body-frame pose as the initial pose for subsequent resets."""
        pos = self._body.getPosition()
        rot = self._body.getRotation()
        self.cfg.init_state.pos = (pos.x(), pos.y(), pos.z())
        self.cfg.init_state.rot = (rot.x(), rot.y(), rot.z(), rot.w())
        self._spawn_transform = self._get_spawn_transform()

    def set_center_of_mass_pose(
        self,
        pos: tuple[float, float, float],
        rot: tuple[float, float, float, float],
    ) -> None:
        """Set the world center-of-mass position and body orientation."""
        agx_pos = agx.Vec3(*pos)
        agx_rot = agx.Quat(*rot)
        self._body.setRotation(agx_rot)
        # Important that offset is calculated after rotating since rotation will move center of mass.
        center_of_mass_offset = self._body.getCmPosition() - self._body.getPosition()
        self._body.setPosition(agx_pos - center_of_mass_offset)

    def set_root_velocity(
        self,
        lin_vel: tuple[float, float, float],
        ang_vel: tuple[float, float, float],
    ) -> None:
        agx_lin_vel = agx.Vec3(*lin_vel)
        agx_ang_vel = agx.Vec3(*ang_vel)
        self._body.setVelocity(agx_lin_vel)
        self._body.setAngularVelocity(agx_ang_vel)

    @override
    def reset(self) -> None:
        self._body.setTransform(self._spawn_transform)
        self._body.setVelocity(agx.Vec3(*self.cfg.init_state.lin_vel))
        self._body.setAngularVelocity(agx.Vec3(*self.cfg.init_state.ang_vel))

    @override
    def reset_relaxation_status(self) -> ResetRelaxationStatus:
        default_body_name = self._body.getName()
        body_cfgs = self.cfg.relaxation.bodies or (RelaxedBodyCfg(body=default_body_name),)
        self._validate_relaxation_bodies(body_cfgs, default_body_name)
        return velocity_status_for_bodies(
            name=self.cfg.name or default_body_name,
            body_cfgs=body_cfgs,
            bodies=(self._body,),
        )

    def _validate_relaxation_bodies(self, body_cfgs: tuple[RelaxedBodyCfg, ...], default_body_name: str) -> None:
        for body_cfg in body_cfgs:
            name = body_cfg.body
            if name != default_body_name:
                raise RuntimeError(
                    f"Rigid body assets only supports relaxation of themselves, i.e. '{name}' should be changed to '{default_body_name}'."
                )

    @property
    def body(self) -> agx.RigidBody:
        return self._body


class OpenPlxRigidBody(RigidBody):
    """Rigid body loaded from a named body in an OpenPLX file."""

    cfg: OpenPlxRigidBodyCfg
    _visual_geometry_uuids: list[agx.Uuid]

    @override
    def _initialize_impl(self) -> None:
        self.cfg.validate()
        self._initialize_body(self._load_body())

    @override
    def _build_geometry(self) -> agxCollide.Geometry:
        raise RuntimeError("OpenPlxRigidBody geometry is loaded from OpenPLX.")

    def _load_body(self) -> agx.RigidBody:
        def collect_bodies(assembly: agxSDK.Assembly) -> list[agx.RigidBody]:
            bodies = list(assembly.getRigidBodies())
            for subassembly in assembly.getAssemblies():
                bodies.extend(collect_bodies(subassembly))
            return bodies

        cfg = self.cfg
        load_cfg = cfg.plx_cfg if cfg.visible else cfg.plx_cfg.replace(visible=False)
        openplx_load = load_cfg.class_type(load_cfg)
        # Unlike articulations, rigid bodies do not use OpenPLX signals. Keep
        # the compiled scene local so it is released after extracting the body.
        result, assembly = openplx_load.load()

        # We need to know which geometries to add to the sensor environment.
        self._visual_geometry_uuids = [
            geometry.getUuid() for geometry in result.toAgxVisualsMapper().getAddedVisualGeometries()
        ]

        # Make sure there is exactly one rigidbody in the model
        bodies = collect_bodies(assembly)
        if len(bodies) != 1:
            raise RuntimeError(
                f"OpenPLX model {cfg.plx_cfg.model_name!r} in {cfg.plx_cfg.model_path} must contain exactly one rigid body; "
                f"found {len(bodies)}."
            )

        # Get the body, and indirectly make sure it has the correct name
        try:
            qualified_body_name = get_agx_name(result, cfg.body_name)
        except KeyError as exception:
            raise RuntimeError(
                f"Rigid body {cfg.body_name!r} was not found in {cfg.plx_cfg.model_path}."
            ) from exception
        body = assembly.getRigidBody(qualified_body_name)
        if body is None:
            raise RuntimeError(f"Object {qualified_body_name!r} found in {cfg.plx_cfg.model_path} is not a rigid body")

        return body

    @override
    def _create_visual(self) -> None:
        # The OpenPLX loader creates the file-defined visuals

        # But at least visualize cm-frame
        if self.cfg.visible and self.cfg.cm_frame_visual:
            agxRender.createAxes(self._body.getFrame(), self._body.getCmFrame().getLocalMatrix(), 1)

    @override
    def add_to_sensor_environment(self, environment: agxSensor.Environment) -> None:
        for geometry in self._body.getGeometries():
            # Only add collision geometries.
            if geometry.getEnableCollisions() and geometry.getUuid() not in self._visual_geometry_uuids:
                environment.add(geometry)


class BoxRigidBody(RigidBody):
    cfg: BoxRigidBodyCfg

    @override
    def _build_geometry(self) -> agxCollide.Geometry:
        sx, sy, sz = self.cfg.size
        shape_obj = agxCollide.Box(sx * 0.5, sy * 0.5, sz * 0.5)
        return agxCollide.Geometry(shape_obj)


class SphereRigidBody(RigidBody):
    cfg: SphereRigidBodyCfg

    @override
    def _build_geometry(self) -> agxCollide.Geometry:
        return agxCollide.Geometry(agxCollide.Sphere(self.cfg.radius))


class CylinderRigidBody(RigidBody):
    cfg: CylinderRigidBodyCfg

    @override
    def _build_geometry(self) -> agxCollide.Geometry:
        return agxCollide.Geometry(agxCollide.Cylinder(self.cfg.radius, self.cfg.height))


class CapsuleRigidBody(RigidBody):
    cfg: CapsuleRigidBodyCfg

    @override
    def _build_geometry(self) -> agxCollide.Geometry:
        return agxCollide.Geometry(agxCollide.Capsule(self.cfg.radius, self.cfg.height))


class MeshRigidBody(RigidBody):
    cfg: MeshRigidBodyCfg

    def replace_mesh(self, mesh_file: Path, visual_mesh_file: Path, scale: tuple[float, float, float]) -> None:
        """Replace the collision and visual mesh.

        Preserve geometry settings, update mass properties, and refresh any
        existing sensor environment registration.
        """
        shape = self._build_mesh(mesh_file, visual_mesh_file, scale)
        geometry = self._body.getGeometries()[0]
        # AGX snapshots mesh vertices when the geometry is added to the sensor environment.
        # We therefore need to re-add the geometry each time the mesh is potentially updated.
        environment = agxSensor.Environment.get(self.sim)
        was_registered = environment.remove(geometry) if environment is not None else False
        try:
            geometry.replace(0, shape)
        finally:
            if was_registered and environment is not None:
                environment.add(geometry)
        self._body.updateMassProperties()

    @override
    def _build_geometry(self) -> agxCollide.Geometry:
        mesh_file = self.cfg.mesh_file
        visual_mesh_file = self.cfg.visual_mesh_file if self.cfg.visual_mesh_file else mesh_file
        if mesh_file is None or mesh_file is MISSING:
            raise ValueError("MeshRigidBody requires mesh_file to be set.")
        mesh_shape = self._build_mesh(mesh_file, visual_mesh_file, self.cfg.scale)
        return agxCollide.Geometry(mesh_shape)

    def _build_mesh(
        self, mesh_file: Path, visual_mesh_file: Path, scale: tuple[float, float, float]
    ) -> agxCollide.Trimesh | agxCollide.Convex:
        rotation_and_scale = agx.Matrix3x3(agx.Vec3(*scale))
        match self.cfg.mesh_type:
            case "convex":
                mesh = agxUtil.createConvex(str(mesh_file), rotation_and_scale)
            case "trimesh":
                mesh = agxUtil.createTrimesh(
                    str(mesh_file), agxCollide.Trimesh.REMOVE_DUPLICATE_VERTICES, rotation_and_scale
                )
            case _:
                raise ValueError(f"Unsupported mesh_type: {self.cfg.mesh_type!r}")
        render_data = agxUtil.createRenderData(str(visual_mesh_file), rotation_and_scale)
        mesh.setRenderData(render_data)
        return mesh

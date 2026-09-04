from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import agx
import agxCollide
import agxOSG
import agxSDK
import agxUtil
from agxPythonModules.utils.environment import root, simulation

from agxcave.agxenvs.assets.asset_base import AssetBase
from agxcave.agxenvs.relaxation import ResetRelaxationStatus, velocity_status_for_bodies
from agxcave.agxenvs.relaxation_cfg import RelaxedBodyCfg
from agxcave.agxenvs.scene.materials.material import apply_material
from agxcave.agxenvs.utils.configclass import MISSING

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

    def __init__(self, cfg: RigidBodyCfg, *, clone_source: RigidBody | None = None) -> None:
        """Construct a body, optionally cloning AGX geometry from ``clone_source``.

        Subclasses receive their normal constructor call for both paths, so any
        configuration-derived subclass state is initialized before AssetBase
        starts the asset lifecycle.
        """
        self._clone_source = clone_source
        super().__init__(cfg)

    def _initialize_impl(self) -> None:
        if self._clone_source is None:
            body = agx.RigidBody(self._build_geometry())
        else:
            self._initialize_clone_from(self._clone_source)
            body = self._clone_source.body.clone(True)

        self._initialize_body(body)
        if self._clone_source is None:
            self.sim.add(self._body)
        else:
            self.sim.add(self._body, True)

    def _initialize_body(self, body: agx.RigidBody) -> None:
        mm: agxSDK.MaterialManager = simulation().getMaterialManager()
        self._mat = mm.getMaterial(self.cfg.material_name)
        if self._mat is None:
            self._mat = agx.Material(self.cfg.material_name)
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

    def _create_visual(self) -> None:
        try:
            if self._clone_source is None:
                self._create_initial_visual()
            else:
                self._create_clone_visual()
        finally:
            # The source is required only during construction; retaining it
            # would unnecessarily keep the complete source asset alive.
            self._clone_source = None

    def _create_initial_visual(self) -> None:
        """Create visuals for a newly built or loaded body."""
        node = agxOSG.createVisual(self._body, root())
        r, g, b = self.cfg.color

        if self.cfg.texture_file:
            agxOSG.setDiffuseColor(node, agx.Vec4f(1.0, 1.0, 1.0, 1.0))
            scale_u, scale_v = self.cfg.texture_scale
            agxOSG.setTexture(
                node,
                self.cfg.texture_file,
                self.cfg.texture_repeat,
                agxOSG.DIFFUSE_TEXTURE,
                scale_u,
                scale_v,
            )
        else:
            agxOSG.setDiffuseColor(node, agx.Vec4f(r, g, b, 1.0))

        if self.cfg.cm_frame_visual:
            agxOSG.createAxes(self._body, self._body.getCmFrame().getLocalMatrix(), root(), 1)

    def get_material(self, name: str) -> agx.Material:
        if name != self.cfg.material_name:
            raise KeyError(name)
        return self._mat

    def set_root_pose(
        self,
        pos: tuple[float, float, float],
        rot: tuple[float, float, float, float],
    ) -> None:

        agx_pos = agx.Vec3(*pos)
        agx_rot = agx.Quat(*rot)
        self._body.setRotation(agx_rot)
        self._body.setPosition(agx_pos)

    def set_root_velocity(
        self,
        lin_vel: tuple[float, float, float],
        ang_vel: tuple[float, float, float],
    ) -> None:
        agx_lin_vel = agx.Vec3(*lin_vel)
        agx_ang_vel = agx.Vec3(*ang_vel)
        self._body.setVelocity(agx_lin_vel)
        self._body.setAngularVelocity(agx_ang_vel)

    def reset(self) -> None:
        self._body.setTransform(self._spawn_transform)
        self._body.setVelocity(agx.Vec3(*self.cfg.init_state.lin_vel))
        self._body.setAngularVelocity(agx.Vec3(*self.cfg.init_state.ang_vel))

    def clone(self, cfg: RigidBodyCfg) -> RigidBody:
        """Create an independent body with shared render data from this body."""
        return type(self)(cfg, clone_source=self)

    def _initialize_clone_from(self, source: RigidBody) -> None:
        """Copy subclass state required before the clone visual is created."""

    def _create_clone_visual(self) -> None:
        self._create_initial_visual()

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

    def _initialize_impl(self) -> None:
        if self._clone_source is not None:
            super()._initialize_impl()
            return

        self.cfg.validate()
        self._initialize_body(self._load_body())
        # OpenPLX creates visual nodes only for its file-defined geometry.
        self._visual_geometry_indices = self._find_visual_geometry_indices()

    def _build_geometry(self) -> agxCollide.Geometry:
        raise RuntimeError("OpenPlxRigidBody geometry is loaded from OpenPLX.")

    def _load_body(self) -> agx.RigidBody:
        def collect_bodies(assembly: agxSDK.Assembly) -> list[agx.RigidBody]:
            bodies = list(assembly.getRigidBodies())
            for subassembly in assembly.getAssemblies():
                bodies.extend(collect_bodies(subassembly))
            return bodies

        cfg = self.cfg
        openplx_load = cfg.plx_cfg.class_type(cfg.plx_cfg)
        _, assembly = openplx_load.load()

        # Make sure there is exactly one rigidbody in the model
        bodies = collect_bodies(assembly)
        if len(bodies) != 1:
            raise RuntimeError(
                f"OpenPLX model {cfg.plx_cfg.model_name!r} in {cfg.plx_cfg.model_path} must contain exactly one rigid body; "
                f"found {len(bodies)}."
            )

        # Get the body, and indirectly make sure it has the correct name
        qualified_body_name = f"{cfg.plx_cfg.model_name}.{cfg.body_name}"
        body = assembly.getRigidBody(qualified_body_name)
        if body is None:
            raise RuntimeError(
                f"Rigid body {qualified_body_name!r} was not found in OpenPLX file {cfg.plx_cfg.model_path}."
            )

        return body

    def _create_initial_visual(self) -> None:
        # The OpenPLX loader creates the file-defined visuals

        # But at least visualize cm-frame
        if self.cfg.cm_frame_visual:
            agxOSG.createAxes(self._body, self._body.getCmFrame().getLocalMatrix(), root(), 1)

    def _initialize_clone_from(self, source: RigidBody) -> None:
        """Reuse visual geometry indices; AGX clones preserve geometry order."""
        if not isinstance(source, OpenPlxRigidBody):
            raise TypeError("OpenPlxRigidBody can only be cloned from another OpenPlxRigidBody.")
        self._visual_geometry_indices = source._visual_geometry_indices

    def _create_clone_visual(self) -> None:
        geometries = list(self._body.getGeometries())
        # Do not create visuals for collision-only geometries.
        for index in self._visual_geometry_indices:
            agxOSG.createVisual(geometries[index], root())
        if self.cfg.cm_frame_visual:
            agxOSG.createAxes(self._body, self._body.getCmFrame().getLocalMatrix(), root(), 1)

    def _find_visual_geometry_indices(self) -> tuple[int, ...]:
        """Return body geometries for which OpenPLX created an OSG visual."""
        return tuple(
            index
            for index, geometry in enumerate(self._body.getGeometries())
            if len(agxOSG.findGeometryNodes(geometry, root())) > 0
        )


class BoxRigidBody(RigidBody):
    cfg: BoxRigidBodyCfg

    def _build_geometry(self) -> agxCollide.Geometry:
        sx, sy, sz = self.cfg.size
        shape_obj = agxCollide.Box(sx * 0.5, sy * 0.5, sz * 0.5)
        return agxCollide.Geometry(shape_obj)


class SphereRigidBody(RigidBody):
    cfg: SphereRigidBodyCfg

    def _build_geometry(self) -> agxCollide.Geometry:
        return agxCollide.Geometry(agxCollide.Sphere(self.cfg.radius))


class CylinderRigidBody(RigidBody):
    cfg: CylinderRigidBodyCfg

    def _build_geometry(self) -> agxCollide.Geometry:
        return agxCollide.Geometry(agxCollide.Cylinder(self.cfg.radius, self.cfg.height))


class CapsuleRigidBody(RigidBody):
    cfg: CapsuleRigidBodyCfg

    def _build_geometry(self) -> agxCollide.Geometry:
        return agxCollide.Geometry(agxCollide.Capsule(self.cfg.radius, self.cfg.height))


class MeshRigidBody(RigidBody):
    cfg: MeshRigidBodyCfg

    def _build_geometry(self) -> agxCollide.Geometry:
        mesh_file = self.cfg.mesh_file
        visual_mesh_file = self.cfg.visual_mesh_file if self.cfg.visual_mesh_file else mesh_file
        if mesh_file is None or mesh_file is MISSING:
            raise ValueError("MeshRigidBody requires mesh_file to be set.")
        mesh_shape = self._build_trimesh_shape(mesh_file, visual_mesh_file, self.cfg.scale)
        return agxCollide.Geometry(mesh_shape)

    def _build_trimesh_shape(
        self, mesh_file: str, visual_mesh_file: str, scale: tuple[float, float, float]
    ) -> agxCollide.Trimesh:
        m = agx.Matrix3x3(agx.Vec3(*scale))
        mesh: agxCollide.Trimesh = agxUtil.createTrimesh(
            mesh_file, agxCollide.Trimesh.REMOVE_DUPLICATE_VERTICES, m, agx.Vec3()
        )
        render_data = agxUtil.createRenderData(visual_mesh_file, m, agx.Vec3())
        mesh.setRenderData(render_data)
        return mesh

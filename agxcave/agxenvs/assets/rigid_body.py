from __future__ import annotations

from typing import TYPE_CHECKING
from abc import ABC, abstractmethod

import agx
import agxSDK
import agxCollide
import agxUtil
import agxOSG
from agxPythonModules.utils.environment import root, simulation

from agxcave.agxenvs.assets.asset_base import AssetBase
from agxcave.agxenvs.scene.materials.material import apply_material
from agxcave.agxenvs.reset_relaxation import RelaxedBodyCfg, ResetRelaxationStatus, velocity_status_for_bodies
from agxcave.agxenvs.utils.configclass import MISSING

if TYPE_CHECKING:
    from .rigid_body_cfg import (
        RigidBodyCfg,
        BoxRigidBodyCfg,
        SphereRigidBodyCfg,
        CylinderRigidBodyCfg,
        CapsuleRigidBodyCfg,
        MeshRigidBodyCfg,
    )


class RigidBody(AssetBase, ABC):
    """Rigid body asset backed by a single agx.RigidBody."""

    cfg: RigidBodyCfg

    def _initialize_impl(self) -> None:
        sim = simulation()

        geom = self._build_geometry()

        mm: agxSDK.MaterialManager = simulation().getMaterialManager()
        self._mat: agx.Material = mm.getMaterial(self.cfg.material_name)  # type: ignore
        if self._mat is None:
            self._mat = agx.Material(self.cfg.material_name)
        self._mat.getBulkMaterial().setDensity(self.cfg.density)

        body = agx.RigidBody(geom)
        if self.cfg.name is not None:
            body.setName(self.cfg.name)

        self._spawn_transform = self._get_spawn_transform()
        body.setTransform(self._spawn_transform)
        self._apply_motion_control(body)

        body.setVelocity(agx.Vec3(*self.cfg.init_state.lin_vel))
        body.setAngularVelocity(agx.Vec3(*self.cfg.init_state.ang_vel))
        apply_material(self._mat, body)

        self._body = body
        sim.add(self._body)

    @abstractmethod
    def _build_geometry(self) -> agxCollide.Geometry:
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

    def get_material(self, ref: str | None = None) -> agx.Material:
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

    def reset_relaxation_status(self) -> ResetRelaxationStatus:
        relaxed_cfg = self.cfg.relaxed
        body_name = self._relaxation_body_name()
        body_cfgs = relaxed_cfg.bodies or (
            RelaxedBodyCfg(
                body=body_name,
            ),
        )
        return velocity_status_for_bodies(
            name=self.cfg.name or body_name,
            body_cfgs=body_cfgs,
            body_getter=self._get_relaxation_body,
        )

    def _get_relaxation_body(self, name: str) -> agx.RigidBody:
        body_name = self._relaxation_body_name()
        if name not in {body_name, self.cfg.name}:
            raise RuntimeError(f"Rigid body asset '{self.cfg.name}' cannot resolve relaxation body '{name}'.")
        return self._body

    def _relaxation_body_name(self) -> str:
        get_name = getattr(self._body, "getName", None)
        if callable(get_name):
            name = get_name()
            if name:
                return str(name)
        return self.cfg.name or "body"

    @property
    def body(self) -> agx.RigidBody:
        return self._body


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

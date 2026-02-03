from __future__ import annotations

from typing import TYPE_CHECKING
from dataclasses import MISSING, _MISSING_TYPE
from abc import ABC, abstractmethod

import agx
import agxSDK
import agxCollide
import agxIO
import agxOSG
from agxPythonModules.utils.environment import root, simulation

from agxcave.agxenvs.assets.asset_base import AssetBase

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

    def __init__(self, cfg: RigidBodyCfg):
        super().__init__(cfg)

    def _initialize_impl(self) -> None:
        sim = simulation()

        geom = self._build_geometry()

        mm: agxSDK.MaterialManager = simulation().getMaterialManager()
        self._mat: agx.Material = mm.getMaterial(self.cfg.material_name)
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

        self._body = body
        sim.add(self._body)

    @abstractmethod
    def _build_geometry(self) -> agxCollide.Geometry:
        raise NotImplementedError

    def _build_convex_shape(self, mesh_file: str, scale: tuple[float, float, float]) -> agxCollide.Convex:
        reader = agxIO.MeshReader()
        reader.readFile(mesh_file)
        raw_vertices = reader.getVertices()
        indices = reader.getIndices()

        sx, sy, sz = scale
        scale_vec = agx.Vec3(sx, sy, sz)
        scaled = agx.Vec3Vector()
        for v in raw_vertices:
            scaled.append(agx.Vec3.mul(v, scale_vec))

        return agxCollide.Convex(scaled, indices, f"convex_{self.cfg.name}")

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
        agxOSG.setDiffuseColor(node, agx.Vec4f(r, g, b, 1.0))
        if self.cfg.cm_frame_visual:
            agxOSG.createAxes(self._body, self._body.getCmFrame().getLocalMatrix(), root(), 1)

    def get_material(self, ref: str | None = None) -> agx.Material:
        return self._mat

    def reset(self) -> None:
        self._body.setTransform(self._spawn_transform)
        self._body.setVelocity(agx.Vec3(*self.cfg.init_state.lin_vel))
        self._body.setAngularVelocity(agx.Vec3(*self.cfg.init_state.ang_vel))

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
        if mesh_file is None or isinstance(mesh_file, _MISSING_TYPE) or mesh_file is MISSING:
            raise ValueError("MeshRigidBody requires mesh_file to be set.")
        convex_shape = self._build_convex_shape(mesh_file, self.cfg.scale)
        return agxCollide.Geometry(convex_shape)

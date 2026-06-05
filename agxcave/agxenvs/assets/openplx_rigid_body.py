from __future__ import annotations

from typing import TYPE_CHECKING

import agx
import agxOpenPLX
import agxSDK

from agxPythonModules.utils.environment import application, root

from agxcave.agxenvs.assets.asset_base import AssetBase
from agxcave.agxenvs.assets.articulation import reset_bodies, reset_constraints

if TYPE_CHECKING:
    from .openplx_rigid_body_cfg import OpenPlxRigidBodyCfg


class OpenPlxRigidBody(AssetBase):
    """Passive asset loaded from an OpenPLX file and exposed as a single rigid body."""

    cfg: OpenPlxRigidBodyCfg
    body: agx.RigidBody
    ref_body: agx.RigidBody
    _assembly: agxSDK.Assembly
    _openplx_result: agxOpenPLX.LoadResult
    _bodies: list[agx.RigidBody]
    _constraints: list[agx.Constraint]
    _body_transforms: list[agx.AffineMatrix4x4]
    _assembly_transform: agx.AffineMatrix4x4

    def _initialize_impl(self) -> None:
        load_args = [str(self.cfg.plx_cfg.model_path), root()]
        if self.cfg.plx_model_name is not None:
            opt_params = agxOpenPLX.OptParams().withModelName(self.cfg.plx_model_name)
            load_args.append(opt_params)

        self._openplx_result = application().loadOpenPlxFile(*load_args)
        self._assembly = self._openplx_result.assembly().get()  # type: ignore

        self.body = self._require_body(self.cfg.body_name)
        self.ref_body = self.body

        self._bodies = self._collect_bodies()
        self._constraints = self._collect_constraints()

        self.set_root_pose(self.cfg.init_state.pos, self.cfg.init_state.rot)
        self._body_transforms = [rb.getLocalTransform() for rb in self._bodies]
        self._assembly_transform = self._assembly.getFrame().getMatrix()  # type: ignore

    def _create_visual(self) -> None:
        pass

    def _collect_bodies(self) -> list[agx.RigidBody]:
        bodies: list[agx.RigidBody] = []

        def _recursive_add_rigid_bodies_in_assembly(assembly: agxSDK.Assembly) -> None:
            bodies.extend(assembly.getRigidBodies())
            for subassembly in assembly.getAssemblies():
                _recursive_add_rigid_bodies_in_assembly(subassembly)

        _recursive_add_rigid_bodies_in_assembly(self._assembly)
        return bodies

    def _collect_constraints(self) -> list[agx.Constraint]:
        constraints: list[agx.Constraint] = []

        def _recursive_add_constraints_in_assembly(assembly: agxSDK.Assembly) -> None:
            constraints.extend(assembly.getConstraints())
            for subassembly in assembly.getAssemblies():
                _recursive_add_constraints_in_assembly(subassembly)

        _recursive_add_constraints_in_assembly(self._assembly)
        return constraints

    def _resolve_body_name(self, body_name: str) -> str:
        if self.cfg.plx_model_name is None or "." in body_name:
            return body_name
        return f"{self.cfg.plx_model_name}.{body_name}"

    def _require_body(self, body_name: str) -> agx.RigidBody:
        resolved_name = self._resolve_body_name(body_name)
        body = self._assembly.getRigidBody(resolved_name)  # type: ignore
        if body is None:
            raise RuntimeError(
                f"Rigid body {resolved_name!r} was not found in OpenPLX asset {self.cfg.plx_cfg.model_path!s}."
            )
        return body

    def get_material(self, ref: str | None = None) -> agx.Material:
        body = self.body if ref is None else self._require_body(ref)
        geometries = body.getGeometries()
        if not geometries:
            raise RuntimeError(f"Rigid body {body.getName()!r} does not contain any geometries.")
        material = geometries[0].getMaterial()
        # if material is None:
        #     raise RuntimeError(f"Rigid body {body.getName()!r} does not have a material assigned.")
        return material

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

    def reset(self) -> None:
        reset_bodies(self._bodies, self._body_transforms)
        reset_constraints(self._constraints, rebind=False)
        self._assembly.setPosition(self._assembly_transform.getTranslate())
        self._assembly.setRotation(self._assembly_transform.getRotate())

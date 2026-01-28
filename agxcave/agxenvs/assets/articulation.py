# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from __future__ import annotations

import logging
from typing import List, TYPE_CHECKING, Literal, Dict
from collections.abc import Sequence
import re

import agx
import agxUtil
import agxOSG
import agxSDK
import agxPowerLine
import agxOpenPLX

from agxPythonModules.utils.environment import simulation
from agxcave.agxenvs.assets.asset_base import AssetBase
from agxcave.agxenvs.sim.tools import root
from agxcave.agxenvs.scene.materials.material import apply_material

if TYPE_CHECKING:
    from .articulation_cfg import ArticulationCfg
    from agxcave.agxenvs.control import JointInterface

logger = logging.getLogger(__name__)


class Articulation(AssetBase):
    """
    Base for any multi-body AGX asset (Cart, Robot, …).
    Subclasses implement:
      - build(self, sim, cfg)  → should create bodies & joints and call
           self._register_body(name, body)
           self._register_joint(name, joint)
      - reset(self)            → put it back to its initial pose
    """

    cfg: ArticulationCfg
    ref_body: agx.RigidBody
    joint_interface: JointInterface
    _assembly: agxSDK.Assembly
    _openplx_result: agxOpenPLX.LoadResult
    _constraints: List
    _bodies: List
    _body_transforms: List
    _assembly_transform: agx.AffineMatrix4x4
    _rr: agxUtil.ReconfigureRequest

    def __init__(self, cfg: ArticulationCfg):
        # simulation handle
        self.sim = simulation()
        self.tool: agx.RigidBody | EndEffector | None = None
        self.materials: dict[str, agx.Material] = {}
        self._merged_body: agx.MergedBody = None

        # class for transforming constrained bodies according to joint angles
        self._rr = agxUtil.ReconfigureRequest()
        super().__init__(cfg)

    def _initialize_impl(self):
        # call the subclass build; it must fill self.bodies & self.joints
        raise NotImplementedError("Articulation subclasses must implement __initialize_impl()")

    @property
    def openplx_result(self) -> agxOpenPLX.LoadResult:
        return self._openplx_result

    def get_material(self, ref: str | None = None) -> agx.Material:
        assert ref is not None
        return self.materials[ref]

    def _create_visual(self):
        pass

    def cache_body_transforms(self) -> None:
        self._body_transforms = [rb.getLocalTransform() for rb in self._bodies]
        self._assembly_transform = self._assembly.getFrame().getMatrix()  # type: ignore

    def create_and_add_merged_body(self):
        '''
        Creates a agx::MergedBody and adds all the bodies in the self._bodies list to that merged body
        '''
        # assume that all bodies already as been added to the merged body. Re-adding it to the simulation
        # will make the merged body active again
        if self._merged_body is not None:
            simulation().add(self._merged_body)
        # A merged body has not been created yet. Make sure to add all the bodies in the articulation
        # to a merged body that is merged with the parent body
        else:
            self._merged_body = agx.MergedBody()

            pb = self._bodies[0]
            for rb in self._bodies[1:]:
                # bodies can already be in a merged body. For example tracks. How should that be handled?
                # for now only ignore
                if agx.MergedBody.get(rb) is None:
                    assert self._merged_body.add(agx.MergedBodyEmptyEdgeInteraction(rb, pb))

            simulation().add(self._merged_body)

    def remove_merged_body(self):
        if self._merged_body is not None:
            simulation().remove(self._merged_body)

    def _collect_bodies(self) -> List[agx.RigidBody]:
        '''
        Utility method for collecting all the bodies in the self._assembly
        '''
        bodies = []

        def _recursive_add_rigid_bodies_in_assembly(assembly, bodies):
            bodies.extend(assembly.getRigidBodies())
            for a in assembly.getAssemblies():
                _recursive_add_rigid_bodies_in_assembly(a, bodies)

        _recursive_add_rigid_bodies_in_assembly(self._assembly, bodies)

        return bodies

    def _collect_constraints(self) -> List[agx.Constraint]:
        '''
        Utility method for collecting all the constraints in the self._assembly
        '''
        constraints = []

        def _recursive_add_constraints_in_assembly(assembly, constraints):
            constraints.extend(assembly.getConstraints())
            for a in assembly.getAssemblies():
                _recursive_add_constraints_in_assembly(a, constraints)

        _recursive_add_constraints_in_assembly(self._assembly, constraints)

        return constraints

    def _collect_materials(self) -> Dict[str, agx.Material]:
        '''
        Utility method for collecting all unique materials in the self._assembly
        '''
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

    def get_mass(self) -> float:
        mass = 0
        for body in self._bodies:
            mass += body.getMassProperties().getMass()

        return mass

    def set_joint_positions(
        self,
        joint_positions: dict[str, float],
        prefer: Literal["hinge", "prismatic"] = "prismatic",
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

        joint_groups = self.joint_interface.joints
        pos_vec = agxUtil.ConstraintPositionVector()

        for jname, v in joint_positions.items():
            joint_group = joint_groups[jname]

            if prefer == "hinge":
                joints = joint_group.hinge_joints or joint_group.prismatic_joints
            elif prefer == "prismatic":
                joints = joint_group.prismatic_joints or joint_group.hinge_joints
            else:
                raise ValueError(f"Unknown 'prefer' value {prefer!r}")

            if not joints:
                raise ValueError(f"Joint group {jname!r} has no joints")

            for joint in joints:
                c_pos = agxUtil.ConstraintPosition(
                    joint.constraint,
                    joint.affine.inv_map(v),  # type: ignore
                )
                pos_vec.append(c_pos)

        # Wrap the assembly in a Collection
        col = agxSDK.Collection()
        col.add(self._assembly)

        # Compute transforms
        tf_vec = agxUtil.BodyTransformVector()
        ok = self._rr.computeTransforms(col, self.ref_body, pos_vec, tf_vec)
        if not ok:
            col.remove(self._assembly)
            raise RuntimeError("AGX Reconfiguration failed in computeTransforms")

        # Apply to the simulation
        self._rr.applyTransforms(col, pos_vec, tf_vec)
        col.remove(self._assembly)

        if rebind:
            for cp in pos_vec:
                cp.constraint.rebind()

    def set_joint_effort_limits(
        self,
        joint_effort_limits: dict[str, tuple[float, float]],
    ) -> None:
        joint_groups = self.joint_interface.joints

        for jname, limit in joint_effort_limits.items():
            joint_groups[jname].joint_effort_limit = limit

    def reset(self):
        """
        Return the bodies/joints to their starting configuration.
        """
        raise NotImplementedError("Articulation subclasses must implement reset()")

    def find_bodies(
        self, name_keys: str | Sequence[str], preserve_order: bool = False
    ) -> tuple[list[int], list[str]]:
        """Return (indices, names) of bodies whose names match `name_keys`."""
        body_name_list = list(self.bodies.keys())
        matched_names = _match_names(name_keys, body_name_list, preserve_order)
        idxs = [body_name_list.index(n) for n in matched_names]
        return idxs, matched_names

    def find_joints(self, name_keys, preserve_order=False):
        joint_name_list = list(self.joints.keys())
        matched_names = _match_names(name_keys, joint_name_list, preserve_order)
        idxs = [joint_name_list.index(n) for n in matched_names]
        return idxs, matched_names

    # ---- required by SceneEntityCfg ----------------------------------
    @property
    def body_names(self):
        return list(self.bodies.keys())

    @property
    def num_bodies(self):
        return len(self.bodies)

    @property
    def joint_names(self):
        return self.cfg.joint_names

    @property
    def num_joints(self):
        return len(self.cfg.joint_names)


class EndEffector:
    def __init__(self, body_name: str, material_name: str, tt_obs: agx.ObserverFrame | None = None):
        sim = simulation()
        self.body: agx.RigidBody = sim.getRigidBody(body_name)  # type: ignore
        self.material: agx.Material = agx.Material(material_name)
        # If None, just use the body frame.
        self.tool_tip = tt_obs if tt_obs else agx.ObserverFrame(self.body, agx.AffineMatrix4x4())

        apply_material(self.material, self.body)
        agxOSG.createVisual(self.tool_tip, root(), 0.5)


def _match_names(patterns, name_list, preserve_order):
    if isinstance(patterns, str):
        patterns = [patterns]
    matched = []
    for pat in patterns:
        rx = re.compile(pat)
        matched += [n for n in name_list if rx.fullmatch(n)]
    if not preserve_order:
        matched = sorted(set(matched), key=name_list.index)
    else:
        # uniquify but preserve the regex order
        seen = set()
        uniq = []
        for n in matched:
            if n not in seen:
                uniq.append(n)
                seen.add(n)
        matched = uniq
    return matched


def reset_bodies(rbs: List[agx.RigidBody], ts: List[agx.AffineMatrix4x4]):
    for rb, t in zip(rbs, ts):
        rb.setLocalTransform(t)
        rb.setVelocity(agx.Vec3())
        rb.setAngularVelocity(agx.Vec3())
    return rbs, ts


def reset_constraints(cs: List[agx.Constraint], rebind: bool = False):
    for c in cs:
        if rebind:
            c.rebind()

        if c.asPrismatic():
            p: agx.Prismatic = c.asPrismatic()
            p.getLock1D().setPosition(0.0)
            p.getMotor1D().setLockedAtZeroSpeed(False)
        elif c.asHinge():
            h = c.asHinge()
            hinge_angle = agx.RotationalAngle.safeCast(h.getAttachmentPair().getAngle(0))
            hinge_angle.setWindingNumber(0)
            h.getLock1D().setPosition(0.0)
            h.getMotor1D().setLockedAtZeroSpeed(False)
    return cs


def reset_powerline(powerline: agxPowerLine.PowerLine):
    for u in powerline.getUnits():
        for i in range(u.getNumActiveDimensions()):
            d = u.getActiveDimension(i)
            rb = d.getOrReserveBody()
            rb.setAngularVelocity(agx.Vec3())
            rb.setVelocity(agx.Vec3())
    return powerline

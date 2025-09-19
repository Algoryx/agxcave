# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from __future__ import annotations

import logging
from typing import List, Dict, TYPE_CHECKING, Mapping, Iterable
from collections.abc import Sequence
import re

from prettytable import PrettyTable

import agx
import agxUtil
import agxOSG
import agxSDK
import agxVehicle
import agxPowerLine

from agxPythonModules.utils.environment import simulation
from agxcave.agxenvs.assets.asset_base import AssetBase
from agxcave.agxenvs.sim.tools import root
from agxcave.agxenvs.scene.materials.material import apply_material

if TYPE_CHECKING:
    from .asset_cfg import ArticulationCfg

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
    _assembly: agxSDK.Assembly
    _constraints: List
    _bodies: List
    _body_transforms: List
    _assembly_transform: agx.AffineMatrix4x4
    _rr: agxUtil.ReconfigureRequest

    def __init__(self, cfg: ArticulationCfg, sim=None):
        # simulation handle
        self.sim = sim or simulation()
        self.tool: agx.RigidBody | EndEffector | None = None
        self.tracks: List[agxVehicle.Track] | None = None
        self.materials: Dict[str, agx.Material] = {}
        # containers for build()
        self.bodies = {}  # name -> agx.RigidBody
        self.joints = {}  # name -> agx.Constraint
        # class for transforming constrained bodies according to joint angles
        self._rr = agxUtil.ReconfigureRequest()
        super().__init__(cfg)

    def _initialize_impl(self):
        # call the subclass build; it must fill self.bodies & self.joints
        raise NotImplementedError("Articulation subclasses must implement __initialize_impl()")

    def get_material(self, key):
        return self.materials[key]

    def _create_visual(self):
        # create a visual for every registered body
        for body in self.bodies.values():
            node = agxOSG.createVisual(body, root())
            # optionally color them if cfg provides a dict of colors
            if hasattr(self.cfg, "color_map") and body in self.cfg.color_map:
                c = self.cfg.color_map[body]
                agxOSG.setDiffuseColor(node, agxOSG.Vec4f(*c, 1.0))

    def cache_body_transforms(self) -> None:
        self._body_transforms = [rb.getLocalTransform() for rb in self._bodies]
        self._assembly_transform = self._assembly.getFrame().getMatrix()  # type: ignore

    def _set_locked_at_zero_speed(self, enabled: bool):
        for constraint in self._constraints:
            spec = constraint.asPrismatic() or constraint.asHinge()
            if spec is None:
                continue
            spec.getMotor1D().setLockedAtZeroSpeed(enabled)

    def get_mass(self) -> float:
        """
        Get total mass of robot
        """
        mass = 0
        for body in self._bodies:
            mass += body.getMassProperties().getMass()

        return mass

    def set_joint_positions(self, joint_positions: Mapping[str, float]) -> None:
        """
        Reconfigure so that the named joints take on the given positions.

        Parameters
        ----------
        joint_positions : Mapping[str, float]
            Map from joint constraint name → desired position (radians for hinges).

        Raises
        ------
        KeyError
            If one or more joint names are invalid.
        RuntimeError
            If AGX's computeTransforms fails.
        """
        # Check for invalid joints
        all_constraints = {c.getName(): c for c in self._constraints}  # type: ignore
        missing = [jn for jn in joint_positions if jn not in all_constraints]
        if missing:
            tbl = _build_joint_table(all_constraints.keys())
            logger.error(
                "Unknown joint name(s) %r in assembly %r:\n%s",
                missing,
                self._assembly.getName(),
                tbl,
            )
            raise KeyError(f"Invalid joint name(s): {missing!r}")

        # Wrap the assembly in a Collection
        col = agxSDK.Collection()
        col.add(self._assembly)

        pos_vec = agxUtil.ConstraintPositionVector()
        for jn, pos in joint_positions.items():
            pos_vec.append(agxUtil.ConstraintPosition(all_constraints[jn], pos))  # type: ignore

        # Compute transforms
        tf_vec = agxUtil.BodyTransformVector()
        ok = self._rr.computeTransforms(col, self.ref_body, pos_vec, tf_vec)
        if not ok:
            raise RuntimeError("AGX Reconfiguration failed in computeTransforms")

        # Apply to the simulation
        self._rr.applyTransforms(col, pos_vec, tf_vec)

        col.remove(self._assembly)

        # Debug log what has moved
        logger.debug(
            "Applied transforms to joints %s (count=%d)",
            list(joint_positions),
            len(tf_vec),  # type: ignore
        )

    def _register_body(self, name: str, body: agx.RigidBody):
        self.bodies[name] = body

    def _register_joint(self, name: str, joint: agx.Constraint):
        self.joints[name] = joint

    ###########
    # Subclasses MUST implement these two:
    ###########

    def reset(self):
        """
        Return the bodies/joints to their starting configuration.
        """
        raise NotImplementedError("Articulation subclasses must implement reset()")

    """
    Operations - Finders.
    """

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
        return list(self.joints.keys())

    @property
    def num_joints(self):
        return len(self.joints)


class EndEffector:
    def __init__(
        self, body_name: str, material_name: str, tt_obs: agx.ObserverFrame | None = None
    ):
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


def _build_joint_table(names: Iterable[str]) -> str:
    """Helper to render a one-column PrettyTable of available joint names."""
    tbl = PrettyTable(["Available joints"])
    tbl.align["Available joints"] = "l"
    for n in sorted(names):
        tbl.add_row([n])
    return str(tbl)

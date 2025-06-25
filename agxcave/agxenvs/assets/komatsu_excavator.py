from __future__ import annotations

import os
import logging
from typing import TYPE_CHECKING, List, Iterable, Mapping
from prettytable import PrettyTable

import agx
import agxOSG
import agxSDK
import agxUtil
import agxVehicle

from agxPythonModules.utils.environment import simulation, application, root
from agxPythonModules.agxGym.envs.models.model_utils import (
    reset_bodies,
    reset_constraints,
)
from agxcave.agxenvs.assets.articulation import Articulation
from agxcave.agxenvs.assets.signals import Signals

if TYPE_CHECKING:
    from agxcave.agxenvs.assets.komatsu_excavator_cfg import KomatsuExcavatorCfg

logger = logging.getLogger(__name__)


class KomatsuExcavator(Articulation):

    cfg: KomatsuExcavatorCfg
    model_path: str
    ref_body: agx.RigidBody
    bucket_body: agx.RigidBody
    signals: Signals
    _assembly: agxSDK.Assembly
    _bodies: List
    _tracks: List
    _constraints: List
    _init_transforms: List
    _rr: agxUtil.ReconfigureRequest

    def __init__(self, cfg: KomatsuExcavatorCfg, sim=None):
        super().__init__(cfg, sim)

    def _initialize_impl(self):

        # Load OpenPLX scene
        dir_path = os.path.dirname(os.path.abspath(__file__))
        self.model_path = os.path.join(dir_path, "models", "KomatsuExcavator")
        file_path = os.path.join(self.model_path, "excavator.openplx")
        result = application().loadOpenPlxFile(file_path, root())
        assembly = result.assembly().get()
        self._assembly = assembly

        # add signals attribute and reconfigure request
        self.signals = Signals(simulation(), result, self.cfg.signal_interface_name)
        self._rr = agxUtil.ReconfigureRequest()

        # Reference body for reconfiguration and bucket for convenience
        self.ref_body = self._assembly.getRigidBody("KomatsuExcavator.Body")  # type: ignore
        self.bucket_body = self._assembly.getRigidBody("KomatsuExcavator.Bucket")  # type: ignore
        self._tracks = self._setup_tracks()

        # collect all bodies
        bodies = list(self._assembly.getRigidBodies())  # type: ignore
        for track in self._tracks:
            bodies.extend(track.getRigidBodies())
        self._bodies = bodies
        # Cache constraints and transforms
        self._constraints = list(self._assembly.getConstraints())  # type: ignore
        self._init_transforms = [rb.getLocalTransform() for rb in bodies]

    @property
    def tracks(self):
        return self._tracks

    def reset(self):
        reset_bodies(self._bodies, self._init_transforms)
        reset_constraints(self._constraints)
        # Take a few simulation steps to get in a relaxed state
        for _ in range(10):
            simulation().stepForward()
        simulation().setTimeStamp(0.0)  # type: ignore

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

        # Debug log what has moved
        logger.debug(
            "Applied transforms to joints %s (count=%d)",
            list(joint_positions),
            len(tf_vec),  # type: ignore
        )

    def _setup_tracks(self):
        # [0.001].scale in the name scales the obj mesh
        shoe_visual_data = agxOSG.readNodeFile(
            os.path.join(self.model_path, "excavator_shoe.obj.[0.001].scale"),
            False,
        )
        shoe_visual_transform = agxOSG.Transform()
        shoe_visual_transform.addChild(shoe_visual_data)

        sim = simulation()
        track_ids = [
            "KomatsuExcavator.right_track",
            "KomatsuExcavator.left_track",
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

    def get_mass(self) -> float:
        """
        Get total mass of excavator
        """
        mass = 0
        for body in self._bodies:
            mass += body.getMassProperties().getMass()

        return mass


def _build_joint_table(names: Iterable[str]) -> str:
    """Helper to render a one-column PrettyTable of available joint names."""
    tbl = PrettyTable(["Available joints"])
    tbl.align["Available joints"] = "l"
    for n in sorted(names):
        tbl.add_row([n])
    return str(tbl)

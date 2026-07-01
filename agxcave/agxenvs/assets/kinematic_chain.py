from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import agx
import agxModel

if TYPE_CHECKING:
    from .articulation import Articulation
    from .kinematic_chain_cfg import KinematicChainCfg

Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]
Pose = tuple[Quat, Vec3]


class KinematicChain:
    """Wrapper around ``agxModel.SerialKinematicChain`` for articulated assets.

    The chain is constructed from an :class:`Articulation` instance together with a
    :class:`KinematicChainCfg`. The configuration specifies the base and end body,
    and optionally a fixed end-effector offset relative to the end body.

    If no explicit ``ee_offset`` is provided, the chain uses
    ``articulation.cfg.ee_frame_name`` when available to derive the local end-effector
    offset from an existing mate connector (observer frame) in the OpenPLX model.

    Example:
        In an articulation config:

        .. code-block:: python

            kinematic_chain = KinematicChainCfg(
                base_body="panda_link0",
                end_body="panda_hand",
            )

        Access the underlying AGX chain through :attr:`chain`.
    """

    def __init__(
        self,
        articulation: Articulation,
        cfg: KinematicChainCfg,
    ) -> None:
        self._cfg = cfg
        self._base = articulation.get_rigid_body(cfg.base_body)
        self._agx_chain = _create_agx_serial_chain(articulation, cfg)

    def compute_FK_b(self, q: Sequence[float]) -> Pose:
        """Compute forward kinematics in the chain base frame."""
        status, pose = self._agx_chain.computeForwardKinematics(q)
        if status != agxModel.KinematicChain.SUCCESS:
            raise RuntimeError("Failed to compute forward kinematics.")
        return tuple(pose.getRotate()), tuple(pose.getTranslate())

    def compute_FK_w(self, q: Sequence[float]) -> Pose:
        """Compute forward kinematics in the world frame."""
        rot_b, pos_b = self.compute_FK_b(q)
        ee_base = agx.AffineMatrix4x4(agx.Quat(*rot_b), agx.Vec3(*pos_b))
        ee_world = ee_base * self.base_transform_w
        return tuple(ee_world.getRotate()), tuple(ee_world.getTranslate())

    def compute_IK_b(
        self,
        *,
        q_current: Sequence[float],
        p_target: Sequence[float],
        rot_target: Sequence[float],
    ) -> list[float] | None:
        """Solve IK for a target pose in the chain base frame."""
        agx_position = agx.Vec3(*p_target)
        agx_rot = agx.Quat(*rot_target)
        target_pose = agx.AffineMatrix4x4(agx_rot, agx_position)
        status, angles = self._agx_chain.computeInverseKinematics(target_pose, q_current)
        if status != agxModel.KinematicChain.SUCCESS:
            return None
        return list(angles)

    @property
    def cfg(self) -> KinematicChainCfg:
        return self._cfg

    @property
    def agx_chain(self) -> agxModel.SerialKinematicChain:
        return self._agx_chain

    @property
    def base_transform_w(self) -> agx.AffineMatrix4x4:
        return self._base.getFrame().getMatrix()

    @property
    def joints(self) -> list[agx.Constraint]:
        jvec: agx.ConstraintRefVector = self._agx_chain.getJoints()  # type: ignore
        return list(jvec)

    @property
    def controllable_joints(self) -> list[agx.Constraint]:
        """Chain joints that contribute scalar DoFs to FK/IK."""
        joints = [joint for joint in self.joints if joint.getNumDOF() != 6]
        if len(joints) != self._agx_chain.getNumJoints():
            raise RuntimeError(f"Expected {self._agx_chain.getNumJoints()} controllable joints, got {len(joints)}.")
        return joints


def _create_agx_serial_chain(
    articulation: Articulation,
    cfg: KinematicChainCfg,
) -> agxModel.SerialKinematicChain:
    """
    Factory method for building a SerialKinematicChain
    throws if invalid
    """
    base = articulation.get_rigid_body(cfg.base_body)
    end = articulation.get_rigid_body(cfg.end_body)

    end_effector_offset = _get_end_effector_offset(
        articulation=articulation,
        end=end,
        cfg=cfg,
    )

    chain = agxModel.SerialKinematicChain(
        articulation.sim,
        base,
        end,
        end_effector_offset,
    )

    if not chain.isValid():
        raise RuntimeError(f"Failed to create kinematic chain: base={base.getName()!r}, end={end.getName()!r}.")

    return chain


def _get_end_effector_offset(
    articulation: Articulation,
    end: agx.RigidBody,
    cfg: KinematicChainCfg,
) -> agx.AffineMatrix4x4:
    if cfg.ee_offset is not None:
        return agx.AffineMatrix4x4(
            agx.Quat(*cfg.ee_offset.rot),
            agx.Vec3(*cfg.ee_offset.pos),
        )

    if articulation.cfg.ee_frame_name is not None:
        observer = articulation.get_observer_frame(articulation.cfg.ee_frame_name)
        observer_world_transform = observer.getFrame().getMatrix()
        end_world_transform = end.getFrame().getMatrix()
        return observer_world_transform * end_world_transform.inverse()

    return agx.AffineMatrix4x4()

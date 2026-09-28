from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Sequence

from agxcave.agxenvs.utils.agx_math import AgxPose, AgxTwist

if TYPE_CHECKING:
    from agxcave.agxenvs.assets.kinematic_chain import KinematicChain

    from .ik_methods_cfg import DifferentialIKMethodCfg, PositionIKMethodCfg


class BaseIKMethod[TargetT](ABC):
    """Common interface for methods that convert task-space targets to joint-space targets."""

    @abstractmethod
    def compute_joint_targets(
        self,
        kinematic_chain: KinematicChain,
        *,
        q_current: Sequence[float],
        current_pose: AgxPose,
        target: TargetT,
    ) -> list[float] | None:
        raise NotImplementedError


class PositionIKMethod(BaseIKMethod[AgxPose]):
    """Compute joint positions for a target pose in the chain base frame, by solving the inverse kinematics."""

    def __init__(self, cfg: PositionIKMethodCfg) -> None:
        self.cfg = cfg

    def compute_joint_targets(
        self,
        kinematic_chain: KinematicChain,
        *,
        q_current: Sequence[float],
        current_pose: AgxPose,
        target: AgxPose,
    ) -> list[float] | None:
        return kinematic_chain.compute_joint_position_targets_ik_b(
            q_current=q_current,
            target_pose=target,
        )


class PositionDifferentialIKMethod(BaseIKMethod[AgxPose]):
    """Compute joint positions for a target pose in the chain base frame.

    Uses differential kinematics to compute the joint targets.
    """

    def __init__(self, cfg: DifferentialIKMethodCfg) -> None:
        self.cfg = cfg

    def compute_joint_targets(
        self,
        kinematic_chain: KinematicChain,
        *,
        q_current: Sequence[float],
        current_pose: AgxPose,
        target: AgxPose,
    ) -> list[float] | None:
        return kinematic_chain.compute_joint_position_targets_differential_ik_b(
            q_current=q_current,
            current_pose=current_pose,
            target_pose=target,
            solver=self.cfg.solver,
            damping_coefficient=self.cfg.damping_coefficient,
        )


class VelocityDifferentialIKMethod(BaseIKMethod[AgxTwist]):
    """Compute joint velocities for a target twist in the chain base frame.

    Uses differential kinematics to compute the joint targets.
    """

    def __init__(self, cfg: DifferentialIKMethodCfg) -> None:
        self.cfg = cfg

    def compute_joint_targets(
        self,
        kinematic_chain: KinematicChain,
        *,
        q_current: Sequence[float],
        current_pose: AgxPose,
        target: AgxTwist,
    ) -> list[float] | None:
        return kinematic_chain.compute_joint_velocity_targets_differential_ik_b(
            q_current=q_current,
            target_twist=target,
            solver=self.cfg.solver,
            damping_coefficient=self.cfg.damping_coefficient,
        )

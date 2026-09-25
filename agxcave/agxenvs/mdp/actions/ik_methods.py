from __future__ import annotations

from typing import TYPE_CHECKING, Sequence, cast
from abc import ABC, abstractmethod

from agxcave.agxenvs.utils.agx_math import AgxPose

if TYPE_CHECKING:
    from agxcave.agxenvs.assets.kinematic_chain import KinematicChain

    from .ik_methods_cfg import DifferentialIKMethodCfg, PositionIKMethodCfg


class BaseIKMethod(ABC):
    """Common interface for methods that convert task-space targets to joint-space targets."""

    @abstractmethod
    def compute_joint_targets(
        self,
        kinematic_chain: KinematicChain,
        *,
        q_current: Sequence[float],
        current_pose: AgxPose,
        target: AgxPose | Sequence[float],
    ) -> list[float] | None:
        raise NotImplementedError


class PositionIKMethod(BaseIKMethod):
    """Compute joint positions for a target pose in the chain base frame, by solving the inverse kinematics."""

    def __init__(self, cfg: PositionIKMethodCfg) -> None:
        self.cfg = cfg

    def compute_joint_targets(
        self,
        kinematic_chain: KinematicChain,
        *,
        q_current: Sequence[float],
        current_pose: AgxPose,
        target: AgxPose | Sequence[float],
    ) -> list[float] | None:
        target_pose = cast(AgxPose, target)
        return kinematic_chain.compute_joint_position_targets_ik_b(
            q_current=q_current,
            target_pose=target_pose,
        )


class PositionDifferentialIKMethod(BaseIKMethod):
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
        target: AgxPose | Sequence[float],
    ) -> list[float] | None:
        target_pose = cast(AgxPose, target)
        return kinematic_chain.compute_joint_position_targets_differential_ik_b(
            q_current=q_current,
            current_pose=current_pose,
            target_pose=target_pose,
            solver=self.cfg.solver,
            damping_coefficient=self.cfg.damping_coefficient,
        )


class VelocityDifferentialIKMethod(BaseIKMethod):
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
        target: AgxPose | Sequence[float],
    ) -> list[float] | None:
        target_twist = cast(Sequence[float], target)
        return kinematic_chain.compute_joint_velocity_targets_differential_ik_b(
            q_current=q_current,
            target_twist=target_twist,
            solver=self.cfg.solver,
            damping_coefficient=self.cfg.damping_coefficient,
        )

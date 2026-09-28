from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Literal, Sequence, assert_never

import agx
import numpy as np

from agxcave.agxenvs.utils.agx_math import AgxPose, AgxTwist, angle_axis_error

if TYPE_CHECKING:
    from agxcave.agxenvs.assets.kinematic_chain import KinematicChain

    from .ik_methods_cfg import BaseIKMethodCfg, DifferentialIKMethodCfg


type JacobianInverseMethod = Literal["pseudoinverse", "damped_least_squares"]


class BaseIKMethod[TargetT](ABC):
    """Common interface for methods that convert task-space targets to joint-space targets."""

    def __init__(self, cfg: BaseIKMethodCfg, chain: KinematicChain) -> None:
        self._chain = chain
        self.cfg = cfg

    @abstractmethod
    def compute_joint_targets(
        self,
        *,
        q_current: Sequence[float],
        target: TargetT,
    ) -> list[float] | None:
        raise NotImplementedError


class PositionIKMethod(BaseIKMethod[AgxPose]):
    """Compute joint positions for a target pose in the chain base frame, by solving the inverse kinematics."""

    def compute_joint_targets(
        self,
        *,
        q_current: Sequence[float],
        target: AgxPose,
    ) -> list[float] | None:
        angles = self._chain.compute_IK_b(q_current=q_current, target_pose=target)
        return angles


class PositionDifferentialIKMethod(BaseIKMethod[AgxPose]):
    """Compute joint positions for a target pose in the chain base frame.

    Uses differential kinematics to compute the joint targets.
    """

    cfg: DifferentialIKMethodCfg

    def compute_joint_targets(
        self,
        *,
        q_current: Sequence[float],
        target: AgxPose,
    ) -> list[float] | None:
        """Compute target joint positions for an end-effector pose using differential inverse kinematics.

        The pose should be expressed in the the chain's base frame.
        """
        current_pose = self._chain.compute_FK_b(q_current)

        current_matrix = agx.AffineMatrix4x4(*current_pose)
        target_matrix = agx.AffineMatrix4x4(*target)
        pose_error = angle_axis_error(current_matrix, target_matrix)
        angular_error_base_frame = np.asarray(current_pose[0] * agx.Vec3(*pose_error[3:]))
        delta_x = np.hstack((pose_error[:3], angular_error_base_frame))

        J = self._chain.compute_jacobian(q_current=q_current)
        if J is None:
            return None

        inverse_jacobian = _compute_inverse_jacobian(J, self.cfg.solver, self.cfg.damping_coefficient)

        delta_q = inverse_jacobian @ delta_x
        q_target = q_current + delta_q
        return list(q_target.squeeze())


class VelocityDifferentialIKMethod(BaseIKMethod[AgxTwist]):
    """Compute joint velocities for a target twist in the chain base frame.

    Uses differential kinematics to compute the joint targets.
    """

    cfg: DifferentialIKMethodCfg

    def compute_joint_targets(
        self,
        *,
        q_current: Sequence[float],
        target: AgxTwist,
    ) -> list[float] | None:
        """Compute target joint velocities for a target end-effector twist using differential inverse kinematics."""

        target_linear_velocity, target_angular_velocity = target
        target_twist = np.array([*target_linear_velocity, *target_angular_velocity], dtype=float)

        jacobian = self._chain.compute_jacobian(q_current=q_current)
        if jacobian is None:
            return None

        inverse_jacobian = _compute_inverse_jacobian(jacobian, self.cfg.solver, self.cfg.damping_coefficient)

        q_dot_target = inverse_jacobian @ target_twist
        return q_dot_target.tolist()


def _compute_inverse_jacobian(
    jacobian: np.ndarray,
    solver: JacobianInverseMethod,
    damping: float,
) -> np.ndarray:
    if solver == "pseudoinverse":
        return np.linalg.pinv(jacobian)
    elif solver == "damped_least_squares":
        system = jacobian @ jacobian.T + damping**2 * np.eye(6)
        return np.linalg.solve(system, jacobian).T

    assert_never(solver)

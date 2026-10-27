from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Sequence, assert_never

import agx
import numpy as np

from agxcave.agxenvs.utils.agx_math import AgxPose, AgxTwist, angle_axis_error

if TYPE_CHECKING:
    from agxcave.agxenvs.assets.kinematic_chain import KinematicChain

    from .ik_methods_cfg import BaseIKMethodCfg, DifferentialIKMethodCfg


type JacobianInverseMethod = Literal["pseudoinverse", "damped_least_squares"]


@dataclass(frozen=True)
class BoomTipPositionTarget:
    """Base-frame tip position and prescribed slew joint position, in chain units."""

    slew_joint_index: int
    slew_position: float
    position_b: agx.Vec3


@dataclass(frozen=True)
class BoomTipVelocityTarget:
    """Base-frame linear velocity for remaining joints and prescribed slew velocity.

    Slew contributes its own tip motion in addition to this velocity.
    Orientation is unconstrained. Joint commands use kinematic-chain units.
    """

    slew_joint_index: int
    slew_velocity: float
    linear_velocity_b: agx.Vec3


class BaseIKMethod:
    """Common interface for methods converting task-space targets to joint-space targets."""

    def __init__(self, cfg: BaseIKMethodCfg, chain: KinematicChain) -> None:
        self._chain = chain
        self.cfg = cfg


class PositionIKMethod(BaseIKMethod):
    """Map base-frame end-effector poses to joint positions using AGX's Orocos IK solver."""

    def solve_pose(self, *, q_current: Sequence[float], pose: AgxPose) -> list[float] | None:
        return self._chain.compute_IK_b(q_current=q_current, target_pose=pose)


class DifferentialIKMethod(BaseIKMethod):
    """Solve fixed task-space objectives with shared Jacobian inversion.

    Targets use the chain base frame. Position and pose solves return joint
    positions; linear velocity and twist solves return joint velocities.
    Each position solve takes one differential step toward the target.
    """

    cfg: DifferentialIKMethodCfg

    def solve_pose(self, *, q_current: Sequence[float], pose: AgxPose) -> list[float] | None:
        """Constrain translation and orientation, returning joint positions."""
        current_pose = self._chain.compute_FK_b(q_current)
        delta_x = _compute_pose_error_b(current_pose, pose)
        delta_q = self._solve(q_current, delta_x, translation_only=False)
        return None if delta_q is None else (np.asarray(q_current) + delta_q).tolist()

    def solve_position(self, *, q_current: Sequence[float], position: agx.Vec3) -> list[float] | None:
        """Constrain translation only, returning joint positions; orientation is free."""
        _, current_position = self._chain.compute_FK_b(q_current)
        error = position - current_position
        delta_q = self._solve(q_current, np.array([*error]), translation_only=True)
        return None if delta_q is None else (np.asarray(q_current) + delta_q).tolist()

    def solve_twist(self, *, q_current: Sequence[float], twist: AgxTwist) -> list[float] | None:
        """Constrain linear and angular velocity, returning joint velocities."""
        linear, angular = twist
        result = self._solve(q_current, np.array([*linear, *angular], dtype=float), translation_only=False)
        return None if result is None else result.tolist()

    def solve_linear_velocity(self, *, q_current: Sequence[float], linear_velocity: agx.Vec3) -> list[float] | None:
        """Return joint velocities for translation only; angular velocity is free."""
        velocity = np.array([*linear_velocity])
        result = self._solve(q_current, velocity, translation_only=True)
        return None if result is None else result.tolist()

    def _solve(
        self, q_current: Sequence[float], task_vector: np.ndarray, *, translation_only: bool
    ) -> np.ndarray | None:
        jacobian = self._chain.compute_jacobian(q_current=q_current)
        if jacobian is None:
            return None
        if translation_only:
            jacobian = jacobian[:3]
        inverse = _compute_inverse_jacobian(jacobian, self.cfg.solver, self.cfg.damping_coefficient)
        return inverse @ task_vector


class BoomTipIKMethod(BaseIKMethod):
    """Solve boom-tip translation with prescribed slew commands.

    Position and velocity solves share Jacobian column exclusion and inversion.
    Both leave orientation unconstrained. Targets use the chain base frame.
    """

    cfg: DifferentialIKMethodCfg

    def solve_position(self, *, q_current: Sequence[float], target: BoomTipPositionTarget) -> list[float] | None:
        """Return joint positions, evaluating FK and the Jacobian at the prescribed slew position."""
        joint_positions = np.asarray(q_current, dtype=float).copy()
        joint_positions[target.slew_joint_index] = target.slew_position
        _, position = self._chain.compute_FK_b(joint_positions.tolist())
        error = target.position_b - position
        delta_x = np.array([*error])
        if not np.any(delta_x):
            return joint_positions.tolist()
        delta_q = self._solve_translation(joint_positions.tolist(), target.slew_joint_index, delta_x)
        if delta_q is None:
            return None
        remaining = np.arange(len(joint_positions)) != target.slew_joint_index
        joint_positions[remaining] += delta_q
        return joint_positions.tolist()

    def solve_linear_velocity(self, *, q_current: Sequence[float], target: BoomTipVelocityTarget) -> list[float] | None:
        """Return joint velocities; prescribed slew adds its own tip motion to the requested translation."""
        joint_velocities = np.zeros(len(q_current))
        joint_velocities[target.slew_joint_index] = target.slew_velocity
        velocity = target.linear_velocity_b
        target_linear = np.array([*velocity])
        if not np.any(target_linear):
            return joint_velocities.tolist()
        remaining_velocities = self._solve_translation(q_current, target.slew_joint_index, target_linear)
        if remaining_velocities is None:
            return None
        remaining = np.arange(len(q_current)) != target.slew_joint_index
        joint_velocities[remaining] = remaining_velocities
        return joint_velocities.tolist()

    def _solve_translation(
        self, q_current: Sequence[float], slew_joint_index: int, task_vector: np.ndarray
    ) -> np.ndarray | None:
        """Solve translation using the joints other than the prescribed slew joint."""
        jacobian = self._chain.compute_jacobian(q_current=q_current)
        if jacobian is None:
            return None
        remaining_jacobian = np.delete(jacobian[:3], slew_joint_index, axis=1)
        inverse = _compute_inverse_jacobian(remaining_jacobian, self.cfg.solver, self.cfg.damping_coefficient)
        return inverse @ task_vector


def _compute_pose_error_b(current_pose: AgxPose, target_pose: AgxPose) -> np.ndarray:
    """Return translation and angular error in the chain base frame."""
    current_matrix = agx.AffineMatrix4x4(*current_pose)
    target_matrix = agx.AffineMatrix4x4(*target_pose)
    pose_error = angle_axis_error(current_matrix, target_matrix)
    angular_error = current_pose[0] * agx.Vec3(*pose_error[3:])
    angular_error_b = np.array([*angular_error])
    return np.hstack((pose_error[:3], angular_error_b))


def _compute_inverse_jacobian(jacobian: np.ndarray, solver: JacobianInverseMethod, damping: float) -> np.ndarray:
    """Compute the Jacobian inverse using the selected numerical method."""
    if solver == "pseudoinverse":
        return np.linalg.pinv(jacobian)
    elif solver == "damped_least_squares":
        system = jacobian @ jacobian.T + damping**2 * np.eye(jacobian.shape[0])
        return np.linalg.solve(system, jacobian).T
    assert_never(solver)

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Sequence, assert_never

import agx
import numpy as np

from agxcave.agxenvs.utils.agx_math import AgxPose, AgxTwist, angle_axis_error

if TYPE_CHECKING:
    from agxcave.agxenvs.assets.kinematic_chain import KinematicChain

    from .ik_methods_cfg import BaseIKMethodCfg, DifferentialIKMethodCfg, VelocityDifferentialIKMethodCfg


type JacobianInverseMethod = Literal["pseudoinverse", "damped_least_squares"]
type TaskSpaceComponent = Literal["linear", "angular"]


@dataclass(frozen=True)
class HybridTarget[TaskTargetT]:
    """Target with directly commanded and IK-solved joints."""

    fixed_joint_targets: dict[int, float]
    """Map from kinematic-chain joint indices to direct joint targets.

    These joints are excluded from the IK solve and retain the specified target
    in the returned joint-space command.
    """

    remaining_task_target: TaskTargetT
    """Task-space target to realize using the remaining joints."""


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
        """Compute joint-space targets for the given task-space target.

        Args:
            q_current: Current joint positions.
            target: Task-space target interpreted by the concrete IK method.

        Returns:
            Joint-space targets, or ``None`` if they could not be computed.
        """
        raise NotImplementedError


class PositionIKMethod(BaseIKMethod[AgxPose]):
    """Map target end-effector poses to joint positions with AGX's Orocos-based IK solver.

    Target poses are expressed in the chain base frame.
    """

    def compute_joint_targets(
        self,
        *,
        q_current: Sequence[float],
        target: AgxPose,
    ) -> list[float] | None:
        angles = self._chain.compute_IK_b(q_current=q_current, target_pose=target)
        return angles


class PositionDifferentialIKMethod(BaseIKMethod[AgxPose]):
    """Map target end-effector poses to joint positions using differential inverse kinematics.

    Target poses are expressed in the chain base frame.
    """

    cfg: DifferentialIKMethodCfg

    def compute_joint_targets(
        self,
        *,
        q_current: Sequence[float],
        target: AgxPose,
    ) -> list[float] | None:
        current_pose = self._chain.compute_FK_b(q_current)

        delta_x = _compute_pose_error_b(current_pose, target, self.cfg.task_space_components)

        jacobian = self._chain.compute_jacobian(q_current=q_current)
        if jacobian is None:
            return None

        jacobian, delta_x = _select_task_space_components(jacobian, delta_x, self.cfg.task_space_components)

        inverse_jacobian = _compute_inverse_jacobian(jacobian, self.cfg.solver, self.cfg.damping_coefficient)

        delta_q = inverse_jacobian @ delta_x
        q_target = q_current + delta_q
        return list(q_target.squeeze())


class VelocityDifferentialIKMethod(BaseIKMethod[AgxTwist]):
    """Map target end-effector twists to joint velocities using differential inverse kinematics.

    Target twists are expressed in the chain base frame.
    """

    cfg: VelocityDifferentialIKMethodCfg

    def compute_joint_targets(
        self,
        *,
        q_current: Sequence[float],
        target: AgxTwist,
    ) -> list[float] | None:
        target_linear_velocity, target_angular_velocity = target
        target_twist = np.array([*target_linear_velocity, *target_angular_velocity], dtype=float)

        jacobian = self._chain.compute_jacobian(q_current=q_current)
        if jacobian is None:
            return None

        jacobian, target_twist = _select_task_space_components(jacobian, target_twist, self.cfg.task_space_components)

        inverse_jacobian = _compute_inverse_jacobian(jacobian, self.cfg.solver, self.cfg.damping_coefficient)

        q_dot_target = inverse_jacobian @ target_twist
        return q_dot_target.tolist()


class HybridPositionIKMethod(BaseIKMethod[HybridTarget[AgxPose]]):
    """Solve task position with selected joint positions held fixed."""

    cfg: DifferentialIKMethodCfg

    def compute_joint_targets(
        self,
        *,
        q_current: Sequence[float],
        target: HybridTarget[AgxPose],
    ) -> list[float] | None:
        joint_positions = np.asarray(q_current, dtype=float).copy()
        fixed_indices = tuple(target.fixed_joint_targets)
        for index, position in target.fixed_joint_targets.items():
            joint_positions[index] = position

        current_pose = self._chain.compute_FK_b(joint_positions.tolist())
        delta_x = _compute_pose_error_b(current_pose, target.remaining_task_target, self.cfg.task_space_components)
        if not np.any(delta_x):
            return joint_positions.tolist()

        jacobian = self._chain.compute_jacobian(q_current=joint_positions.tolist())
        if jacobian is None:
            return None

        jacobian, delta_x = _select_task_space_components(jacobian, delta_x, self.cfg.task_space_components)
        remaining_jacobian = np.delete(jacobian, fixed_indices, axis=1)
        inverse_jacobian = _compute_inverse_jacobian(remaining_jacobian, self.cfg.solver, self.cfg.damping_coefficient)
        unconstrained = np.ones(len(joint_positions), dtype=bool)
        unconstrained[list(fixed_indices)] = False
        joint_positions[unconstrained] += inverse_jacobian @ delta_x
        return joint_positions.tolist()


class HybridVelocityIKMethod(BaseIKMethod[HybridTarget[AgxTwist]]):
    """Solve task velocity with selected joint velocities held fixed."""

    cfg: DifferentialIKMethodCfg

    def compute_joint_targets(
        self,
        *,
        q_current: Sequence[float],
        target: HybridTarget[AgxTwist],
    ) -> list[float] | None:
        joint_velocities = np.zeros(len(q_current))
        fixed_indices = tuple(target.fixed_joint_targets)
        for index, velocity in target.fixed_joint_targets.items():
            joint_velocities[index] = velocity

        linear_velocity, angular_velocity = target.remaining_task_target
        target_twist = np.array([*linear_velocity, *angular_velocity], dtype=float)
        if not np.any(target_twist):
            return joint_velocities.tolist()

        jacobian = self._chain.compute_jacobian(q_current=q_current)
        if jacobian is None:
            return None

        jacobian, target_twist = _select_task_space_components(jacobian, target_twist, self.cfg.task_space_components)
        remaining_jacobian = np.delete(jacobian, fixed_indices, axis=1)

        inverse_jacobian = _compute_inverse_jacobian(remaining_jacobian, self.cfg.solver, self.cfg.damping_coefficient)
        unconstrained = np.ones(len(q_current), dtype=bool)
        unconstrained[list(fixed_indices)] = False
        joint_velocities[unconstrained] = inverse_jacobian @ target_twist
        return joint_velocities.tolist()


def _compute_pose_error_b(
    current_pose: AgxPose,
    target_pose: AgxPose,
    components: tuple[TaskSpaceComponent, ...],
) -> np.ndarray:
    """Return a six-component base-frame error, skipping unused orientation work."""
    if components == ("linear",):
        return np.array([*(target_pose[1] - current_pose[1]), 0.0, 0.0, 0.0])

    current_matrix = agx.AffineMatrix4x4(*current_pose)
    target_matrix = agx.AffineMatrix4x4(*target_pose)
    pose_error = angle_axis_error(current_matrix, target_matrix)
    angular_error_b = np.asarray(current_pose[0] * agx.Vec3(*pose_error[3:]))
    return np.hstack((pose_error[:3], angular_error_b))


def _select_task_space_components(
    jacobian: np.ndarray,
    task_vector: np.ndarray,
    components: tuple[TaskSpaceComponent, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Keep Jacobian rows and target entries for the configured task components."""
    row_indices: list[int] = []
    if "linear" in components:
        row_indices.extend((0, 1, 2))
    if "angular" in components:
        row_indices.extend((3, 4, 5))
    return jacobian[row_indices], task_vector[row_indices]


def _compute_inverse_jacobian(
    jacobian: np.ndarray,
    solver: JacobianInverseMethod,
    damping: float,
) -> np.ndarray:
    """Compute the Jacobian inverse using the selected method."""
    if solver == "pseudoinverse":
        return np.linalg.pinv(jacobian)
    elif solver == "damped_least_squares":
        system = jacobian @ jacobian.T + damping**2 * np.eye(jacobian.shape[0])
        return np.linalg.solve(system, jacobian).T

    assert_never(solver)

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar, Literal, Sequence, assert_never

import numpy as np

from agxcave.agxenvs.utils.agx_math import AgxPose

from .ik_objectives import IKObjective, IKObjectiveType

if TYPE_CHECKING:
    from agxcave.agxenvs.assets.kinematic_chain import KinematicChain

    from .ik_methods_cfg import BaseIKMethodCfg, DifferentialIKMethodCfg


type JacobianInverseMethod = Literal["pseudoinverse", "damped_least_squares"]


class BaseIKMethod[TargetT](ABC):
    """Common typed joint-target computation contract; construction is shared by all IK methods."""

    SUPPORTED_OBJECTIVES: ClassVar[frozenset[IKObjectiveType]]
    cfg: BaseIKMethodCfg[TargetT]

    def __init__(self, cfg: BaseIKMethodCfg[TargetT], chain: KinematicChain, objective: IKObjective[TargetT]) -> None:
        self.validate_objective(objective.type)
        self.cfg = cfg
        self._chain = chain
        self._objective = objective

    @classmethod
    def validate_objective(cls, objective_type: IKObjectiveType) -> None:
        if objective_type not in cls.SUPPORTED_OBJECTIVES:
            raise ValueError(f"{cls.__name__} does not support IK objective {objective_type.name!r}.")

    @abstractmethod
    def compute_joint_targets(self, *, q_current: Sequence[float], target: TargetT) -> list[float] | None:
        """Return joint commands in chain units, or None when the solve fails."""
        raise NotImplementedError


class PositionIKMethod(BaseIKMethod[AgxPose]):
    """Solve full poses using AGX's Orocos IK solver."""

    SUPPORTED_OBJECTIVES = frozenset({IKObjectiveType.POSE})

    def compute_joint_targets(self, *, q_current: Sequence[float], target: AgxPose) -> list[float] | None:
        return self._chain.compute_IK_b(q_current=q_current, target_pose=target)


class DifferentialIKMethod[TargetT](BaseIKMethod[TargetT]):
    """Invert the objective's linearization without inspecting its target type."""

    SUPPORTED_OBJECTIVES = frozenset(
        {IKObjectiveType.POSITION, IKObjectiveType.POSE, IKObjectiveType.LINEAR_VELOCITY, IKObjectiveType.TWIST}
    )
    cfg: DifferentialIKMethodCfg[TargetT]

    def compute_joint_targets(self, *, q_current: Sequence[float], target: TargetT) -> list[float] | None:
        problem = self._objective.build_problem(self._chain, q_current, target)
        if problem.skip_zero_task and not np.any(problem.task_vector):
            return problem.joint_targets.tolist()
        jacobian = self._chain.compute_jacobian(q_current=problem.q)
        if jacobian is None:
            return None
        jacobian = jacobian[self._objective.rows][:, problem.joint_indices]
        inverse = _compute_inverse_jacobian(jacobian, self.cfg.solver, self.cfg.damping_coefficient)
        problem.joint_targets[problem.joint_indices] += inverse @ problem.task_vector
        return problem.joint_targets.tolist()


class BoomTipIKMethod[TargetT](DifferentialIKMethod[TargetT]):
    """Differential IK for objectives that prescribe slew and solve the other joints."""

    SUPPORTED_OBJECTIVES = frozenset({IKObjectiveType.BOOM_TIP_POSITION, IKObjectiveType.BOOM_TIP_VELOCITY})


def _compute_inverse_jacobian(jacobian: np.ndarray, solver: JacobianInverseMethod, damping: float) -> np.ndarray:
    """Compute the Jacobian inverse using the selected numerical method."""
    if solver == "pseudoinverse":
        return np.linalg.pinv(jacobian)
    elif solver == "damped_least_squares":
        system = jacobian @ jacobian.T + damping**2 * np.eye(jacobian.shape[0])
        return np.linalg.solve(system, jacobian).T
    assert_never(solver)

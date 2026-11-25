"""Typed motion objectives, independent of the numerical IK algorithm."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING

import agx
import numpy as np

from agxcave.agxenvs.assets.kinematic_chain import KinematicChain
from agxcave.agxenvs.utils.agx_math import AgxPose, AgxTwist, angle_axis_error

if TYPE_CHECKING:
    from .boom_tip_actions import BoomTipPositionTarget, BoomTipVelocityTarget


class IKObjectiveType(Enum):
    """Internal objective identifiers; enum values have no numerical meaning."""

    POSITION = auto()
    POSE = auto()
    LINEAR_VELOCITY = auto()
    TWIST = auto()
    BOOM_TIP_POSITION = auto()
    BOOM_TIP_VELOCITY = auto()


@dataclass(frozen=True)
class DifferentialIKProblem:
    """Inputs for one differential IK solve.

    Defines the joint positions for Jacobian evaluation, the task-space error
    or requested velocity, the initial joint commands, and which joints the
    solver may adjust.
    """

    q: Sequence[float]
    task_vector: np.ndarray
    joint_targets: np.ndarray
    joint_indices: np.ndarray
    skip_zero_task: bool = False


@dataclass(frozen=True)
class IKObjective[TargetT]:
    """A typed target-to-linearization strategy owned by an action.

    Position objectives start from measured joint positions. Velocity
    objectives start from zero velocity. Prescribed joints are omitted from
    joint_indices and keep their starting command.
    """

    type: IKObjectiveType
    build_problem: Callable[[KinematicChain, Sequence[float], TargetT], DifferentialIKProblem]
    rows: slice


def _position(chain: KinematicChain, q: Sequence[float], target: AgxPose) -> DifferentialIKProblem:
    _, current = chain.compute_FK_b(q)
    return DifferentialIKProblem(q, np.array([*(target[1] - current)]), np.array(q, dtype=float), np.arange(len(q)))


def _pose(chain: KinematicChain, q: Sequence[float], target: AgxPose) -> DifferentialIKProblem:
    current = chain.compute_FK_b(q)
    # angle_axis_error's orientation error is q^-1 * q_d, which AGX (rotations composed left to right)
    # gives in the base frame, the Jacobian's frame: no further rotation.
    vector = angle_axis_error(agx.AffineMatrix4x4(*current), agx.AffineMatrix4x4(*target))
    return DifferentialIKProblem(q, vector, np.array(q, dtype=float), np.arange(len(q)))


def _linear_velocity(chain: KinematicChain, q: Sequence[float], target: AgxTwist) -> DifferentialIKProblem:
    return DifferentialIKProblem(q, np.array([*target[0]]), np.zeros(len(q)), np.arange(len(q)))


def _twist(chain: KinematicChain, q: Sequence[float], target: AgxTwist) -> DifferentialIKProblem:
    return DifferentialIKProblem(q, np.array([*target[0], *target[1]]), np.zeros(len(q)), np.arange(len(q)))


def _boom_tip_position(
    chain: KinematicChain, q: Sequence[float], target: BoomTipPositionTarget
) -> DifferentialIKProblem:
    joints = np.array(q, dtype=float)
    joints[target.slew_joint_index] = target.slew_position
    solve_q = joints.tolist()
    _, current = chain.compute_FK_b(solve_q)
    indices = np.delete(np.arange(len(q)), target.slew_joint_index)
    return DifferentialIKProblem(
        solve_q, np.array([*(target.position_b - current)]), joints, indices, skip_zero_task=True
    )


def _boom_tip_velocity(
    chain: KinematicChain, q: Sequence[float], target: BoomTipVelocityTarget
) -> DifferentialIKProblem:
    joints = np.zeros(len(q))
    joints[target.slew_joint_index] = target.slew_velocity
    indices = np.delete(np.arange(len(q)), target.slew_joint_index)
    return DifferentialIKProblem(q, np.array([*target.linear_velocity_b]), joints, indices, skip_zero_task=True)


POSITION = IKObjective(IKObjectiveType.POSITION, _position, slice(3))
POSE = IKObjective(IKObjectiveType.POSE, _pose, slice(None))
LINEAR_VELOCITY = IKObjective(IKObjectiveType.LINEAR_VELOCITY, _linear_velocity, slice(3))
TWIST = IKObjective(IKObjectiveType.TWIST, _twist, slice(None))
BOOM_TIP_POSITION = IKObjective(IKObjectiveType.BOOM_TIP_POSITION, _boom_tip_position, slice(3))
BOOM_TIP_VELOCITY = IKObjective(IKObjectiveType.BOOM_TIP_VELOCITY, _boom_tip_velocity, slice(3))

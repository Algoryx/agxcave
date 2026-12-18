"""Compute and invert relative tool rotations in radians."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING

import agx
import numpy as np

from agxcave.agxenvs.utils import agx_math

if TYPE_CHECKING:
    from .actions_cfg import TiltFrame

_ROTATION_TOLERANCE = 1e-6  # radians, allowing for float32 orientations


def resolve_relative_tool_rotation(
    current: agx.Quat,
    delta: agx.Vec3,
    tilt_frame: TiltFrame,
    heading: float = 0.0,
) -> agx.Quat:
    """Apply a rotation delta in radians using the configured axes."""
    if tilt_frame == "ee":
        return agx_math.quat_from_angle_axis(delta) * current

    tilt = agx.Vec3(delta.x(), delta.y(), 0.0)
    z_axis = agx.Vec3(0.0, 0.0, 1.0)
    if tilt_frame == "heading":
        tilt = agx.Quat(heading, z_axis) * tilt
    # AGX composes left to right. Turn about tool Z, then tilt about the base axes.
    turn = agx.Quat(delta.z(), z_axis)
    return turn * current * agx_math.quat_from_angle_axis(tilt)


def invert_relative_tool_rotation(
    current: agx.Quat,
    target: agx.Quat,
    tilt_frame: TiltFrame,
    heading: float = 0.0,
    *,
    bounds: tuple[np.ndarray, np.ndarray],
) -> agx.Vec3 | None:
    """Find a rotation delta between per-axis lower and upper limits in radians, or return None."""
    low, high = (np.asarray(limit, dtype=float) for limit in bounds)
    if not np.all(low <= high):
        raise ValueError("Lower rotation limits must not exceed upper limits.")
    angles, turn_constraint = _relative_tool_rotation_components(current, target, tilt_frame, heading)
    analytic = np.asarray(angles)

    def analytic_solution() -> agx.Vec3 | None:
        candidate = angles
        if not np.all((low <= analytic) & (analytic <= high)):
            candidate = _equivalent_rotation_in_bounds(analytic, tilt_frame, low, high)
        if candidate is None:
            return None
        rotation = resolve_relative_tool_rotation(current, candidate, tilt_frame, heading)
        return candidate if rotation_matches(rotation, target) else None

    # Near a horizontal tool axis, rounding can select large, opposing tilt and turn angles.
    prefer_numerical = turn_constraint < 1e-3
    if not prefer_numerical:
        candidate = analytic_solution()
        if candidate is not None:
            return candidate
    if np.all(low == high):
        fixed = agx.Vec3(*low.tolist())
        rotation = resolve_relative_tool_rotation(current, fixed, tilt_frame, heading)
        return fixed if rotation_matches(rotation, target) else None

    target_quaternion = np.asarray(target)

    def orientation_error(delta: np.ndarray) -> np.ndarray:
        rotation = resolve_relative_tool_rotation(current, agx.Vec3(*delta.tolist()), tilt_frame, heading)
        return _rotation_residual(rotation, target_quaternion)

    solution = _solve_bounded_rotation(orientation_error, analytic, low, high)
    if solution is None and prefer_numerical:
        return analytic_solution()
    return solution


def rotation_matches(rotation: agx.Quat, target: agx.Quat) -> bool:
    """Check orientation agreement within float32 precision, including opposite quaternion signs."""
    return bool(np.linalg.norm(_rotation_residual(rotation, np.asarray(target))) <= _ROTATION_TOLERANCE)


def _relative_tool_rotation_components(
    current: agx.Quat,
    target: agx.Quat,
    tilt_frame: TiltFrame,
    heading: float,
) -> tuple[agx.Vec3, float]:
    """Invert the live action's rotation convention and report how well the turn is determined."""
    if tilt_frame == "ee":
        angle, axis = agx_math.angle_axis_from(target * current.inverse())
        return axis * angle, 1.0

    z_axis = agx.Vec3(0.0, 0.0, 1.0)
    base_from_current = current.inverse()
    # Removing a trial tool turn leaves a tilt in the base frame. Its quaternion's Z component is
    # z0*cos(turn/2) + z_pi*sin(turn/2). Choose a turn that makes it zero, so the tilt axis is in XY.
    z0 = (base_from_current * target).z()
    z_pi = (base_from_current * agx.Quat(-math.pi, z_axis) * target).z()
    turn_constraint = math.hypot(z0, z_pi)
    turn = 0.0
    if turn_constraint > 1e-12:
        turn = (2.0 * math.atan2(z0, -z_pi) + math.pi) % (2.0 * math.pi) - math.pi

    tilt = base_from_current * agx.Quat(-turn, z_axis) * target
    angle, axis = agx_math.angle_axis_from(tilt)
    tilt_vector = axis * ((angle + math.pi) % (2.0 * math.pi) - math.pi)
    if tilt_frame == "heading":
        tilt_vector = agx.Quat(-heading, z_axis) * tilt_vector
    return agx.Vec3(tilt_vector.x(), tilt_vector.y(), turn), turn_constraint


def _equivalent_rotation_in_bounds(
    angles: np.ndarray, tilt_frame: TiltFrame, low: np.ndarray, high: np.ndarray
) -> agx.Vec3 | None:
    # EE is one rotation vector. Base and heading have an XY tilt and a separate tool turn.
    groups = (slice(None),) if tilt_frame == "ee" else (slice(0, 2), slice(2, 3))
    candidate = angles.copy()
    for group in groups:
        vector = angles[group]
        lower, upper = low[group], high[group]
        if np.all((lower <= vector) & (vector <= upper)):
            continue

        # All components share one integer turn count. At zero, try the nearest allowed direction.
        direction = vector if np.any(vector) else np.clip(0.0, lower, upper)
        step = math.tau * direction / np.linalg.norm(direction)
        moving = step != 0
        if np.any((lower[~moving] > _ROTATION_TOLERANCE) | (upper[~moving] < -_ROTATION_TOLERANCE)):
            return None
        start = (lower[moving] - vector[moving] - _ROTATION_TOLERANCE) / step[moving]
        stop = (upper[moving] - vector[moving] + _ROTATION_TOLERANCE) / step[moving]
        first = np.ceil(np.max(np.minimum(start, stop)))
        last = np.floor(np.min(np.maximum(start, stop)))
        if first > last:
            return None
        turns = np.clip(0.0, first, last)
        candidate[group] = vector + turns * step

    # Bounds can be rounded to float32. The caller verifies the final orientation.
    return agx.Vec3(*np.clip(candidate, low, high).tolist())


def _rotation_residual(rotation: agx.Quat, target_quaternion: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(rotation)
    if np.dot(quaternion, target_quaternion) < 0:
        quaternion = -quaternion
    # Twice the quaternion chord distance approximates the angle error near the target.
    return 2 * (quaternion - target_quaternion)


def _solve_bounded_rotation(
    orientation_error: Callable[[np.ndarray], np.ndarray], analytic: np.ndarray, low: np.ndarray, high: np.ndarray
) -> agx.Vec3 | None:
    from scipy.optimize import least_squares

    # SciPy requires strictly different bounds for every variable it optimizes.
    free = low < high

    def full_delta(free_angles: np.ndarray) -> np.ndarray:
        delta = low.copy()
        delta[free] = free_angles
        return delta

    def residual(free_angles: np.ndarray) -> np.ndarray:
        return orientation_error(full_delta(free_angles))

    def prefer_small_rotations(free_angles: np.ndarray) -> np.ndarray:
        return np.concatenate((residual(free_angles), 1e-5 * free_angles))

    limits = low[free], high[free]
    neutral = np.clip(0.0, *limits)
    solution = least_squares(prefer_small_rotations, neutral, bounds=limits, gtol=1e-14)
    # Only the four quaternion residuals measure orientation error. The remaining terms favor small angles.
    if np.linalg.norm(solution.fun[:4]) > _ROTATION_TOLERANCE:
        # A weakly constrained axis may need a larger motion for an accurate match.
        initial = np.clip(analytic[free], *limits)
        solution = least_squares(residual, initial, bounds=limits, gtol=1e-14)
        if np.linalg.norm(solution.fun) > _ROTATION_TOLERANCE:
            return None
    return agx.Vec3(*full_delta(solution.x).tolist())

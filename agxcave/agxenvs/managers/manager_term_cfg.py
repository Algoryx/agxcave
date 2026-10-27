# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Callable, Optional, TYPE_CHECKING

import torch

from agxcave.agxenvs.utils.configclass import ConfigBase, MISSING, configclass
from agxcave.agxenvs.utils.noise import NoiseCfg

if TYPE_CHECKING:
    from .scene_entity_cfg import SceneEntityCfg
    from .action_manager import ActionTerm
    from .command_manager import CommandTerm
    from .manager_base import ManagerTermBase

# -----------------------------------------------------------------------------#
#  Base term                                                                    #
# -----------------------------------------------------------------------------#


@configclass
class ManagerTermBaseCfg(ConfigBase):
    """
    Base parameters shared by every manager term.

    Attributes
    ----------
    func
        Pointer to the *callable* (function **or** class instance with ``__call__``)
        that will compute the term.  The callable **must** accept the active
        environment instance as its first argument.

    params
        Keyword arguments forwarded to *func* on every call.  Scene entities
        may be supplied via :class:`SceneEntityCfg` to allow automatic lookup
        inside the AGX simulation world.
    """

    func: Callable | ManagerTermBase = MISSING
    params: dict[str, Any | SceneEntityCfg] = dict()


# -----------------------------------------------------------------------------#
#  Action                                                                       #
# -----------------------------------------------------------------------------#

ActionBounds = tuple[float, float] | dict[str, tuple[float, float]]


@configclass
class ActionTermCfg(ConfigBase):
    """
    Configuration for an *action* term that converts a policy output into
    low-level AGX actuator commands.
    """

    class_type: type["ActionTerm"] = MISSING
    asset_name: str = MISSING
    debug_vis: bool = False
    clip: dict[str, tuple[float, float]] | None = None
    action_bounds: ActionBounds = (-2.0, 2.0)


# -----------------------------------------------------------------------------#
#  Command (high-level goals / trajectories)                                    #
# -----------------------------------------------------------------------------#


@configclass
class CommandTermCfg(ConfigBase):
    """
    Generates high-level commands that are fed into lower-layer controllers.
    """

    class_type: type[CommandTerm] = MISSING
    debug_vis: bool = False
    resampling_time_range: tuple = (float("inf"), float("inf"))


# -----------------------------------------------------------------------------#
#  Curriculum (progressive difficulty)                                          #
# -----------------------------------------------------------------------------#

CurriculumMetric = float | torch.Tensor
"""A real numeric scalar or a real tensor containing exactly one element."""

CurriculumResult = CurriculumMetric | Mapping[str, CurriculumMetric] | None
"""Optional curriculum metrics, either one scalar or a mapping of named scalars."""


@configclass
class CurriculumTermCfg(ManagerTermBaseCfg):
    """
    Progressive-curriculum term that can modify environment parameters online
    and return optional metrics.

    ``func(env, **params)`` may return a real number, a real tensor containing
    exactly one element, a mapping from string names to those values, or
    ``None``. Integer values are accepted and converted to floats. Nested
    mappings, complex values, and tensors with zero or multiple elements are
    unsupported. The manager validates and snapshots metrics during compute.

    On manager reset, a single metric is logged as ``Curriculum/<term>`` and
    named metrics as ``Curriculum/<term>/<metric>``. ``None`` produces no metric;
    the term may still modify the environment and receive reset callbacks.
    """

    func: Callable[..., CurriculumResult] | type[ManagerTermBase] = MISSING


# -----------------------------------------------------------------------------#
#  Observations                                                                 #
# -----------------------------------------------------------------------------#


@configclass
class ObservationTermCfg(ManagerTermBaseCfg):
    """
    Generates one observation signal.
    """

    func: Callable[..., torch.Tensor] = MISSING
    noise: NoiseCfg | None = None  # simple Gaussian noise
    # history_length: int = 0
    # flatten_history_dim: bool = False


@configclass
class ObservationGroupCfg(ConfigBase):
    """
    Combines several :class:`ObservationTermCfg` objects into a single export.
    """

    concatenate_terms: bool = True
    enable_corruption: bool = False
    # history_length: Optional[int] = None
    # flatten_history_dim: bool = False


# -----------------------------------------------------------------------------#
#  Events & Randomizations                                                      #
# -----------------------------------------------------------------------------#


@configclass
class EventTermCfg(ManagerTermBaseCfg):
    """
    Discrete events (resets, domain-randomizations, etc.).
    """

    func: Callable[..., None] = MISSING
    mode: str = MISSING  # "reset", "interval", "custom"
    interval_range_s: Optional[tuple[float, float]] = None
    is_global_time: bool = False
    min_step_count_between_reset: int = 0


# -----------------------------------------------------------------------------#
#  Rewards                                                                      #
# -----------------------------------------------------------------------------#


@configclass
class RewardTermCfg(ManagerTermBaseCfg):
    """
    Computes one scalar reward term.

    ``func`` may be either a stateless reward function or a stateful
    :class:`ManagerTermBase` class that the reward manager instantiates.
    """

    func: Callable[..., torch.Tensor] | type[ManagerTermBase] = MISSING
    weight: float = MISSING  # 0 ⇒ term ignored


# -----------------------------------------------------------------------------#
#  Termination                                                                  #
# -----------------------------------------------------------------------------#


@configclass
class TerminationTermCfg(ManagerTermBaseCfg):
    """
    Boolean termination signal (True to end episode).
    """

    func: Callable[..., torch.Tensor] = MISSING
    time_out: bool = False  # True → goes to "truncated", else "terminated"


# -----------------------------------------------------------------------------#
#  Costs                                                                      #
# -----------------------------------------------------------------------------#


@configclass
class CostTermCfg(ManagerTermBaseCfg):
    """
    Computes one scalar reward term.
    """

    func: Callable[..., torch.Tensor] = MISSING
    weight: float = MISSING  # 0 ⇒ term ignored


# -----------------------------------------------------------------------------#
#  Teleoperation                                                                      #
# -----------------------------------------------------------------------------#

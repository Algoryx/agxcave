"""Configuration for manager terms and observation groups."""

from __future__ import annotations

import math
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

CurriculumResult = dict[str, float] | None
"""Named curriculum metrics as plain floats, or None when there are no metrics."""


@configclass
class CurriculumTermCfg(ManagerTermBaseCfg):
    """
    Progressive-curriculum term that can modify environment parameters online
    and return optional metrics.

    ``func(env, **params)`` returns a dictionary from metric names to plain
    floats, or ``None`` when there are no metrics. Terms convert tensor or NumPy
    values themselves before returning. The manager treats ``None`` as an empty
    dictionary and copies returned dictionaries during compute.

    On manager reset, metrics are logged as ``Curriculum/<term>/<metric>``.
    Empty dictionaries produce no metrics or display values. Class-based terms
    still receive reset callbacks, including when they report no metrics.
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
    clip: tuple[float, float] | None = None
    num_steps: int = 1
    """Number of samples, including the current observation. Must be at least 1.

    A value of 1 uses only the current observation, with no history stacking.
    """
    flatten_history: bool = True
    """Flatten oldest-to-newest history to (1, num_steps * feature_count).

    With num_steps=1, preserve the original observation shape regardless of this setting.
    """

    def validate(self) -> None:
        if self.clip is not None and (
            len(self.clip) != 2 or not all(math.isfinite(bound) for bound in self.clip) or self.clip[0] >= self.clip[1]
        ):
            raise ValueError(f"Invalid clip bounds: {self.clip}.")


@configclass
class ObservationGroupCfg(ConfigBase):
    """
    Combines several :class:`ObservationTermCfg` objects into a single export.
    """

    concatenate_terms: bool = True
    enable_corruption: bool = False
    num_steps: int | None = None
    """Override every term's sample count, including explicit term values. None preserves term settings."""
    flatten_history: bool | None = None
    """Override every term's history layout independently of num_steps. None preserves term settings."""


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

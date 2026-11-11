# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from __future__ import annotations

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
    history_duration: float = 0.0
    """Minimum history span in simulation seconds, including current. Zero disables history.

    With control interval dt, retain ceil(history_duration / dt) + 1 samples.
    History-enabled terms must return (1, *features), with at least one feature axis.
    Missing startup samples repeat the first observation; reset clears old-episode data.
    """
    flatten_history_dim: bool = True
    """Flatten this term's oldest-to-newest history to (1, H * feature_count)."""


@configclass
class ObservationGroupCfg(ConfigBase):
    """
    Combines several :class:`ObservationTermCfg` objects into a single export.
    """

    concatenate_terms: bool = True
    enable_corruption: bool = False
    history_duration: float | None = None
    """Override every term's history duration in seconds; None keeps per-term settings.

    Zero explicitly disables history for the group. This setting also makes the group's
    flatten_history_dim override each term's setting, without adding another history layer.
    """
    flatten_history_dim: bool = True
    """Flatten each term's history before concatenation when history_duration is set."""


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

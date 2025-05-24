from __future__ import annotations

import math
from dataclasses import dataclass, field, MISSING
from typing import Any, Callable, Dict, List, Optional, Tuple, TYPE_CHECKING

import numpy as np
import torch

from agxcave.agxenvs.utils.configclass import configclass
# --- Forward-reference glue for type checkers ---------------------------------
from agxcave.agxenvs.managers.action_manager import ActionTerm
from agxcave.agxenvs.managers.command_manager import CommandTerm
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg

if TYPE_CHECKING:
    from .manager_base import ManagerTermBase
# -----------------------------------------------------------------------------#
#  Base term                                                                    #
# -----------------------------------------------------------------------------#

@configclass
class ManagerTermBaseCfg:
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

@configclass
class ActionTermCfg:
    """
    Configuration for an *action* term that converts a policy output into
    low-level AGX actuator commands.
    """
    class_type: type["ActionTerm"] = MISSING          # required
    asset_name: str = MISSING                         # required
    debug_vis: bool = False                           # optional, has default
    clip: Optional[Dict[str, Tuple[float, float]]] = None   # optional


# -----------------------------------------------------------------------------#
#  Command (high-level goals / trajectories)                                    #
# -----------------------------------------------------------------------------#

@configclass
class CommandTermCfg:
    """
    Generates high-level commands that are fed into lower-layer controllers.
    """
    class_type: type["CommandTerm"] = MISSING
    debug_vis: bool = False


# -----------------------------------------------------------------------------#
#  Curriculum (progressive difficulty)                                          #
# -----------------------------------------------------------------------------#

@configclass
class CurriculumTermCfg(ManagerTermBaseCfg):
    """
    Progressive-curriculum term that can modify environment parameters online
    and return optional metrics.
    """
    func: Callable[..., float | Dict[str, float] | None] = MISSING


# -----------------------------------------------------------------------------#
#  Observations                                                                 #
# -----------------------------------------------------------------------------#

@configclass
class ObservationTermCfg(ManagerTermBaseCfg):
    """
    Generates one observation signal.
    """
    func: Callable[..., torch.Tensor] = MISSING
    noise_std: Optional[float | torch.Tensor] = None      # simple Gaussian noise
    history_length: int = 0
    flatten_history_dim: bool = True


@configclass
class ObservationGroupCfg:
    """
    Combines several :class:`ObservationTermCfg` objects into a single export.
    """

    concatenate_terms: bool = True
    enable_corruption: bool = False
    history_length: Optional[int] = None
    flatten_history_dim: bool = True


# -----------------------------------------------------------------------------#
#  Events & Randomizations                                                      #
# -----------------------------------------------------------------------------#

@configclass
class EventTermCfg(ManagerTermBaseCfg):
    """
    Discrete events (resets, domain-randomizations, etc.).
    """

    func: Callable[..., None] = MISSING
    mode: str = MISSING                     # "reset", "interval", "custom"
    interval_range_s: Optional[Tuple[float, float]] = None
    is_global_time: bool = False
    min_step_count_between_reset: int = 0


# -----------------------------------------------------------------------------#
#  Rewards                                                                      #
# -----------------------------------------------------------------------------#

@configclass
class RewardTermCfg(ManagerTermBaseCfg):
    """
    Computes one scalar reward term.
    """

    func: Callable[..., torch.Tensor] = MISSING
    weight: float = MISSING                 # 0 ⇒ term ignored


# -----------------------------------------------------------------------------#
#  Termination                                                                  #
# -----------------------------------------------------------------------------#

@configclass
class TerminationTermCfg(ManagerTermBaseCfg):
    """
    Boolean termination signal (True to end episode).
    """

    func: Callable[..., torch.Tensor] = MISSING
    time_out: bool = False                  # contributes to time-out tracking?


# -----------------------------------------------------------------------------#
#  Costs                                                                      #
# -----------------------------------------------------------------------------#

@configclass
class CostTermCfg(ManagerTermBaseCfg):
    """
    Computes one scalar reward term.
    """

    func: Callable[..., torch.Tensor] = MISSING
    weight: float = MISSING                 # 0 ⇒ term ignored



# -----------------------------------------------------------------------------#
#  Fallback for Isaac-style @configclass decorator                              #
# -----------------------------------------------------------------------------#

if configclass is None:  # simple “do-nothing” wrapper around @dataclass
    def configclass(_cls=None, **kwargs):  # type: ignore
        def wrap(cls):                     # noqa: D401
            return dataclass(cls, **kwargs)
        return wrap if _cls is None else wrap(_cls)

    # Re-apply the fallback to every class defined above
    for _name, _obj in list(globals().items()):
        if isinstance(_obj, type) and _obj.__name__.endswith("Cfg"):
            globals()[_name] = configclass(_obj)         # re-decorate

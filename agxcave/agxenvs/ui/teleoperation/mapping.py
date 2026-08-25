from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Sequence

from agxcave.agxenvs.managers.action_manager import ActionTerm

if TYPE_CHECKING:
    from .mapping_cfg import TeleoperationMappingCfg


class TeleoperationMapping(ABC):
    """Base class for teleoperation mapping."""

    # FIXME: Why can I not use the type hint `cfg: TeleoperationMappingCfg` here?
    def __init__(self, cfg, action: ActionTerm | None = None) -> None:
        self.cfg: TeleoperationMappingCfg = cfg
        self._action: ActionTerm | None = action

    @abstractmethod
    def reset(self) -> None:
        raise NotImplementedError()

    @property
    @abstractmethod
    def values(self) -> Sequence[float]:
        raise NotImplementedError()

    @property
    @abstractmethod
    def info(self) -> str:
        raise NotImplementedError()

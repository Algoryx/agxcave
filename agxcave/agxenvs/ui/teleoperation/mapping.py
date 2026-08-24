from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from .mapping_cfg import TeleoperationMappingCfg


class TeleoperationMapping(ABC):
    """Base class for teleoperation mapping."""

    # FIXME: Why can I not use a type hint here?
    # def __init__(self, cfg: TeleoperationMappingCfg) -> None:
    def __init__(self, cfg) -> None:
        self.cfg: TeleoperationMappingCfg = cfg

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

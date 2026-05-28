from __future__ import annotations

from typing import Sequence


class ScriptedControllerBase:
    """Base class for scripted controllers that override the action vector."""

    def __init__(self, env, cfg):
        self._env = env
        self.cfg = cfg
        self._completed = False
        self._initialize_impl()

    def _initialize_impl(self) -> None:
        """Optional hook for subclasses to build caches or validate config."""

    def reset(self) -> None:
        self._completed = False

    def get_action(self):
        raise NotImplementedError

    def is_complete(self) -> bool:
        return self._completed

    def get_info(self) -> Sequence[str]:
        return [self.__class__.__name__]

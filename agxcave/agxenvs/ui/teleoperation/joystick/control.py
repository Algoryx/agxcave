from __future__ import annotations

from typing import TYPE_CHECKING, Sequence, override

import numpy as np

from ..control import TeleoperationControl
from . import buttons
from .buttons import CLOSE_BUTTON, TERMINATE_EPISODE_BUTTON, get_button_names
from .mapping import JoystickMapping

if TYPE_CHECKING:
    from agxcave.agxenvs.manager_based_env import ManagerBasedEnv
    from .control_cfg import JoystickControlCfg

# Only import pygame if Joystick is actually used for faster load time and to remove duplicate SDLApplication on macos
_pygame = None


def _load_pygame():
    global _pygame
    if _pygame is None:
        import pygame

        _pygame = pygame
    return _pygame


class JoystickControl(TeleoperationControl):
    """Human control with a joystick using state-based polling."""

    @override
    def __init__(self, env: ManagerBasedEnv, cfg: JoystickControlCfg):
        super().__init__(env, cfg)

        self.cfg: JoystickControlCfg

        # Ensure naming convention is propagated.
        buttons.button_naming_convention = self.cfg.button_naming_convention

    @override
    def _initialize_impl(self) -> None:
        pygame = _load_pygame()
        pygame.init()
        if pygame.joystick.get_count() == 0:
            raise RuntimeError("No joystick detected - please connect a controller.")
        self._human_on = True

        # Ensure joystick info is up-to-date before initialize mappings.
        pygame.event.pump()

    @override
    def get_action(self) -> np.ndarray:
        pygame = _load_pygame()
        for evt in pygame.event.get():
            if evt.type == pygame.QUIT:
                self._should_close = True
            elif evt.type == pygame.JOYBUTTONDOWN:
                if evt.button == CLOSE_BUTTON:
                    self._should_close = True
                elif evt.button == TERMINATE_EPISODE_BUTTON:
                    self._terminate_episode = True

        return super().get_action()

    def should_terminate_episode(self) -> bool:
        return self._terminate_episode

    @override
    def _get_reserved_info(self) -> Sequence[tuple[str, str]]:
        button_names = get_button_names()
        return [
            ("Close application", button_names[CLOSE_BUTTON]),
            ("Terminate episode", button_names[TERMINATE_EPISODE_BUTTON]),
        ]

    def __str__(self) -> str:
        return "\n".join(self.get_info())

    @override
    def _initialize_mappings(self) -> None:
        super()._initialize_mappings()

        assert all(isinstance(mapping, JoystickMapping) for _, mapping in self._mappings)
        self._mappings: list[tuple[str, JoystickMapping]]

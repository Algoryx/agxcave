from __future__ import annotations

from typing import TYPE_CHECKING, Sequence, override

import numpy as np


from ..control import TeleoperationControl
from . import buttons
from .buttons import CLOSE_BUTTON, TERMINATE_EPISODE_BUTTON, get_button_names
from .mapping import JoystickMappingMixin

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
    """Class for teleoperation with a joystick/gamepad."""

    @override
    def __init__(self, env: ManagerBasedEnv, cfg: JoystickControlCfg):
        JoystickMappingMixin.reset_reserved()

        # Ensure naming convention is propagated.
        buttons.naming_convention = cfg.joystick_naming_convention

        super().__init__(env, cfg)

        self.cfg: JoystickControlCfg

        # Joystick always enabled.
        self._is_enabled = True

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
                    self._should_terminate_episode = True

        return super().get_action()

    @override
    def _get_reserved_info(self) -> Sequence[tuple[str, str]]:
        button_names = get_button_names()
        return [
            ("Close application", button_names[CLOSE_BUTTON]),
            ("Terminate episode", button_names[TERMINATE_EPISODE_BUTTON]),
        ]

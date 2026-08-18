from __future__ import annotations

from typing import TYPE_CHECKING, Sequence, override

import numpy as np

from ..control import TeleoperationControl
from .buttons import BUTTON_NAMES, CLOSE_BUTTON, TERMINATE_EPISODE_BUTTON

_pygame = None

if TYPE_CHECKING:
    from .control_cfg import JoystickControlCfg


# Only import pygame if Joystick is actually used for faster load time and to remove duplicate SDLApplication on macos
def _load_pygame():
    global _pygame
    if _pygame is None:
        import pygame

        _pygame = pygame
    return _pygame


class JoystickControl(TeleoperationControl):
    """Human control with a joystick using state-based polling."""

    cfg: JoystickControlCfg

    @override
    def _initialize_impl(self) -> None:
        pygame = _load_pygame()
        pygame.init()
        if pygame.joystick.get_count() == 0:
            raise RuntimeError("No joystick detected - please connect a controller.")
        self._joy = pygame.joystick.Joystick(0)
        self._human_on = True

        # Ensure joystick info is up-to-date before initialize mappings.
        pygame.event.pump()
        self._mappings = {
            name: mapping.class_type(mapping, self._joy) for name, mapping in self.cfg.scalar_mappings.items()
        }

    @override
    def reset(self) -> None:
        self._terminate_episode = False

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

        return np.asarray([mapping.value for mapping in self._mappings.values()], dtype=np.float32)

    def should_terminate_episode(self) -> bool:
        return self._terminate_episode

    def get_info(self) -> Sequence[str]:
        """Return help information for display."""
        lines = ["Joystick Control", "-" * 50]
        for name, mapping in self._mappings.items():
            lines.append(f"{name:<15s} | {mapping.info}")
        lines.append("-" * 50)
        lines.append(f"{BUTTON_NAMES[TERMINATE_EPISODE_BUTTON]} (button {TERMINATE_EPISODE_BUTTON}): Terminate episode")
        lines.append(f"{BUTTON_NAMES[CLOSE_BUTTON]} (button {CLOSE_BUTTON}): Close application")
        return lines

    def __str__(self) -> str:
        return "\n".join(self.get_info())

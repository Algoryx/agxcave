from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Sequence, override

import numpy as np


from ..control import MappingContext, TeleoperationControl
from .buttons import CLOSE_BUTTON, RESERVED_BUTTONS, TERMINATE_EPISODE_BUTTON, get_button_names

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


@dataclass
class JoystickMappingContext(MappingContext):
    button_names: dict[int, str] = field(default_factory=get_button_names)
    _mapped_axes: set[int] = field(default_factory=set)
    _mapped_hats: set[Literal["x", "y"]] = field(default_factory=set)
    _mapped_buttons: set[int] = field(default_factory=set)

    def reserve_axis(self, axis_id: int) -> None:
        """Raises error if axis is already in use, either reserved or mapped."""

        if axis_id in self._mapped_axes:
            raise ValueError(f"Cannot map axis '{axis_id}': axis is already mapped.")

        self._mapped_axes.add(axis_id)

    def reserve_hat(self, hat_axis: Literal["x", "y"]) -> None:
        """Raises error if hat is already in use, either reserved or mapped."""

        if hat_axis in self._mapped_hats:
            raise ValueError(f"Cannot map hat '{hat_axis}': hat is already mapped.")

        self._mapped_hats.add(hat_axis)

    def reserve_button(self, button: int) -> None:
        """Raises error if button is already in use, either reserved or mapped."""

        if button in RESERVED_BUTTONS:
            raise ValueError(f"Cannot map button '{self.button_names[button]}': button is reserved.")
        elif button in self._mapped_buttons:
            raise ValueError(f"Cannot map button '{self.button_names[button]}': button is already mapped.")

        self._mapped_buttons.add(button)


class JoystickControl(TeleoperationControl):
    """Class for teleoperation with a joystick/gamepad."""

    @override
    def __init__(self, env: ManagerBasedEnv, cfg: JoystickControlCfg):

        # Ensure naming convention is propagated.
        context = JoystickMappingContext(button_names=get_button_names(cfg.joystick_naming_convention))

        super().__init__(env, cfg, context)

        self.cfg: JoystickControlCfg
        self._context: JoystickMappingContext  # pyright: ignore[reportIncompatibleVariableOverride]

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
        return [
            ("Close application", self._context.button_names[CLOSE_BUTTON]),
            ("Terminate episode", self._context.button_names[TERMINATE_EPISODE_BUTTON]),
        ]

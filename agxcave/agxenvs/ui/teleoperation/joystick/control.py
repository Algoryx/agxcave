from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Sequence, override

import numpy as np

from ..control import MappingContext, TeleoperationControl
from .buttons import CLOSE_BUTTON, TERMINATE_EPISODE_BUTTON, Button
from .thumbsticks import ThumbstickAxis
from .triggers import Trigger

if TYPE_CHECKING:
    import pygame

    from agxcave.agxenvs.manager_based_env import ManagerBasedEnv
    from .control_cfg import JoystickControlCfg, NamingConvention


class Joystick:
    """Wrapper for either a pygame Controller or a pygame JoystickType.

    A pygame._sdl2.controller.Controller is a unified interface over common
    controller types. If the device is supported, this class wraps a Controller,
    else it fallbacks to wrapping a pygame.joystick.JoystickType.

    NOTE: The device with index 0 will be used. If multiple devices are
    connected there are no guarantees which one will be used.
    """

    def __init__(
        self,
        override_close_button_index: int | None = None,
        override_terminate_episode_button_index: int | None = None,
    ) -> None:
        # Only import pygame if Joystick is actually used for faster load time and to remove duplicate SDLApplication on
        # MacOS.
        import pygame
        from pygame._sdl2 import controller

        # Mappings from input ids to pygame controller input indices.
        self._controller_axis_indices = {
            "left_x": pygame.CONTROLLER_AXIS_LEFTX,
            "left_y": pygame.CONTROLLER_AXIS_LEFTY,
            "right_x": pygame.CONTROLLER_AXIS_RIGHTX,
            "right_y": pygame.CONTROLLER_AXIS_RIGHTY,
            "trigger_left": pygame.CONTROLLER_AXIS_TRIGGERLEFT,
            "trigger_right": pygame.CONTROLLER_AXIS_TRIGGERRIGHT,
        }
        self._controller_button_indices = {
            "a": pygame.CONTROLLER_BUTTON_A,
            "b": pygame.CONTROLLER_BUTTON_B,
            "x": pygame.CONTROLLER_BUTTON_X,
            "y": pygame.CONTROLLER_BUTTON_Y,
            "left_shoulder": pygame.CONTROLLER_BUTTON_LEFTSHOULDER,
            "right_shoulder": pygame.CONTROLLER_BUTTON_RIGHTSHOULDER,
            "back": pygame.CONTROLLER_BUTTON_BACK,
            "start": pygame.CONTROLLER_BUTTON_START,
            "guide": pygame.CONTROLLER_BUTTON_GUIDE,
            "left_stick": pygame.CONTROLLER_BUTTON_LEFTSTICK,
            "right_stick": pygame.CONTROLLER_BUTTON_RIGHTSTICK,
        }

        # It is safe to initialize pygame multiple times.
        pygame.init()
        if not controller.get_init():
            controller.init()

        if controller.get_count() == 0:
            raise RuntimeError("Please connect a joystick/gamepad")

        # Hardcoded to only use the "first" device.
        device_index = 0
        self._joystick = pygame.joystick.Joystick(device_index)

        # Instantiate a Controller if possible to sometimes use instead of Joystick.
        self._is_controller = controller.is_controller(device_index)
        if self._is_controller:
            self._controller = controller.Controller(device_index)

        if self._is_controller:
            self._close_button_index = self._get_button_index(CLOSE_BUTTON)
            self._terminate_episode_button_index = self._get_button_index(TERMINATE_EPISODE_BUTTON)
        else:
            self._close_button_index = (
                CLOSE_BUTTON.fallback_button_index
                if override_close_button_index is None
                else override_close_button_index
            )
            self._terminate_episode_button_index = (
                TERMINATE_EPISODE_BUTTON.fallback_button_index
                if override_terminate_episode_button_index is None
                else override_terminate_episode_button_index
            )

        # Ensure device info is up-to-date before initializing mappings.
        pygame.event.pump()

        # Keep track of already mapped inputs.
        self._mapped_axis_indices: set[int] = set()
        self._mapped_hats: set[Literal["x", "y"]] = set()
        self._mapped_button_indices: set[int] = set()

    def reserve_analog(self, axis: ThumbstickAxis | Trigger, naming_convention: NamingConvention) -> None:
        """Raises error if analog is already in use, either reserved or mapped.

        An analog input is either a thumbstick or a trigger.

        The naming convention is required to format any potential error message.
        """

        axis_index = self._get_analog_index(axis)
        if axis_index in self._mapped_axis_indices:
            name = axis.get_name(naming_convention)
            raise ValueError(f"Cannot map axis {name!r}: axis is already mapped")

        self._mapped_axis_indices.add(axis_index)

    def reserve_hat(self, axis: Literal["x", "y"]) -> None:
        """Raises error if hat is already in use, either reserved or mapped."""

        if axis in self._mapped_hats:
            raise ValueError(f"Cannot map hat {axis!r}: hat is already mapped")

        self._mapped_hats.add(axis)

    def reserve_button(self, button: Button, naming_convention: NamingConvention) -> None:
        """Raises error if button is already in use, either reserved or mapped.

        The naming convention is required to format any potential error message.
        """

        button_index = self._get_button_index(button)
        name = button.get_name(naming_convention)

        reserved_button_indices = {self._close_button_index, self._terminate_episode_button_index}
        if button_index in reserved_button_indices:
            raise ValueError(f"Cannot map button {name!r}: button is reserved")
        elif button_index in self._mapped_button_indices:
            raise ValueError(f"Cannot map button {name!r}: button is already mapped")

        self._mapped_button_indices.add(button_index)

    def read_thumbstick(self, axis: ThumbstickAxis) -> float:
        """Returns the state of the thumbstick axis."""

        if self._is_controller:
            value = self._controller.get_axis(self._get_analog_index(axis))
            # Remap 16-bit signed integer to [-1.0, 1.0]
            limits = np.iinfo(np.int16)
            value /= limits.max if value >= 0 else -limits.min
            return value
        else:
            return self._joystick.get_axis(axis.fallback_axis_index)

    def read_trigger(self, axis: Trigger) -> float:
        """Returns the state of the trigger axis."""

        if self._is_controller:
            value = self._controller.get_axis(self._get_analog_index(axis))
            # Remap positive 16-bit signed integer to [0.0, 1.0]
            limits = np.iinfo(np.int16)
            value /= limits.max
            return value
        else:
            value = self._joystick.get_axis(axis.fallback_axis_index)
            # Remap [-1.0, 1.0] to [0.0, 1.0]
            value = (value + 1.0) / 2
            return value

    def read_hat(self, axis: Literal["x", "y"]) -> float:
        """Returns the state of the hat axis."""

        # Only one hat is supported.
        hat_index = 0

        axis_index = 0 if axis == "x" else 1
        return self._joystick.get_hat(hat_index)[axis_index]

    def read_button(self, button: Button) -> bool:
        """Returns the state of the button."""

        if self._is_controller:
            return self._controller.get_button(self._get_button_index(button))
        else:
            return self._joystick.get_button(button.fallback_button_index)

    def is_close_event(self, event: pygame.Event):
        """Returns True if the user requested to close the simulation."""

        import pygame

        down_event = pygame.CONTROLLERBUTTONDOWN if self._is_controller else pygame.JOYBUTTONDOWN
        return event.type == down_event and event.button == self._close_button_index

    def is_terminate_episode_event(self, event: pygame.Event):
        """Returns True if the user requested to terminate the episode."""

        import pygame

        down_event = pygame.CONTROLLERBUTTONDOWN if self._is_controller else pygame.JOYBUTTONDOWN
        return event.type == down_event and event.button == self._terminate_episode_button_index

    def get_close_button_name(self, naming_convention: NamingConvention) -> str:
        """Returns the close button name used in help text."""

        if self._is_controller:
            return CLOSE_BUTTON.get_name(naming_convention)
        else:
            return f"Button {self._close_button_index}"

    def get_terminate_episode_button_name(self, naming_convention: NamingConvention) -> str:
        """Returns the terminate-episode button name used in help text."""

        if self._is_controller:
            return TERMINATE_EPISODE_BUTTON.get_name(naming_convention)
        else:
            return f"Button {self._terminate_episode_button_index}"

    def _get_analog_index(self, axis: ThumbstickAxis | Trigger) -> int:
        if self._is_controller:
            return self._controller_axis_indices[axis.axis_id]
        else:
            return axis.fallback_axis_index

    def _get_button_index(self, button: Button) -> int:
        if self._is_controller:
            return self._controller_button_indices[button.button_id]
        else:
            return button.fallback_button_index


@dataclass
class JoystickMappingContext(MappingContext):
    naming_convention: NamingConvention = "Playstation 5"
    joystick: Joystick = field(default_factory=Joystick)


class JoystickControl(TeleoperationControl):
    """Class for teleoperation with a joystick/gamepad."""

    cfg: JoystickControlCfg
    _context: JoystickMappingContext

    def __init__(self, env: ManagerBasedEnv, cfg: JoystickControlCfg):
        super().__init__(env, cfg)

        # Joystick is always enabled.
        self._is_enabled = True

    @override
    def _create_context(self) -> JoystickMappingContext:
        joystick = Joystick(
            override_close_button_index=self.cfg.override_close_button_index,
            override_terminate_episode_button_index=self.cfg.override_terminate_episode_button_index,
        )
        return JoystickMappingContext(
            naming_convention=self.cfg.joystick_naming_convention,
            joystick=joystick,
        )

    @override
    def get_action(self) -> np.ndarray:
        import pygame

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self._should_close = True

            # Handle reserved mappings.
            elif self._context.joystick.is_close_event(event):
                self._should_close = True
            elif self._context.joystick.is_terminate_episode_event(event):
                self._should_terminate_episode = True

        # Remaining mappings are handled by superclass.
        return super().get_action()

    @override
    def _get_reserved_info(self) -> Sequence[tuple[str, str]]:
        joystick = self._context.joystick
        naming_convention = self.cfg.joystick_naming_convention
        return [
            ("Close application", joystick.get_close_button_name(naming_convention)),
            ("Terminate episode", joystick.get_terminate_episode_button_name(naming_convention)),
        ]

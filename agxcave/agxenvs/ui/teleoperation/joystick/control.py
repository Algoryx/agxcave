from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Literal, Sequence, override

import numpy as np

from ..control import MappingContext, TeleoperationControl
from .buttons import CLOSE_BUTTON, TERMINATE_EPISODE_BUTTON, Button
from .fallback_input_map_cfg import JoystickFallbackInputMapCfg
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

    def __init__(self, fallback_input_map: JoystickFallbackInputMapCfg | None = None) -> None:
        # Only import pygame if Joystick is actually used for faster load time and to remove duplicate SDLApplication on
        # MacOS.
        import pygame
        from pygame._sdl2 import controller

        self.fallback_input_map = fallback_input_map

        # It is safe to initialize pygame multiple times.
        pygame.init()
        if not controller.get_init():
            controller.init()

        if controller.get_count() == 0:
            raise RuntimeError("Please connect a joystick/gamepad")

        # Hardcoded to only use the "first" device.
        device_index = 0

        self._joystick = pygame.joystick.Joystick(device_index)
        # Use a Controller instead of a Joystick if possible, for buttons and axes.
        self._is_controller = controller.is_controller(device_index)
        if self._is_controller:
            self._controller = controller.Controller(device_index)

            # Mappings from input ids to pygame controller input indices.
            self._axis_indices = {
                "left_x": pygame.CONTROLLER_AXIS_LEFTX,
                "left_y": pygame.CONTROLLER_AXIS_LEFTY,
                "right_x": pygame.CONTROLLER_AXIS_RIGHTX,
                "right_y": pygame.CONTROLLER_AXIS_RIGHTY,
                "trigger_left": pygame.CONTROLLER_AXIS_TRIGGERLEFT,
                "trigger_right": pygame.CONTROLLER_AXIS_TRIGGERRIGHT,
            }
            self._button_indices = {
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

        # Fallback to Joystick.
        else:
            if self.fallback_input_map is None:
                raise ValueError("Gamepad not recognized. Please supply a fallback input map")
            else:
                print("Gamepad not recognized. Using fallback input map")

            # Mappings from input ids to fallback input indices.
            self._axis_indices = {
                "left_x": self.fallback_input_map.thumbstick_left_x,
                "left_y": self.fallback_input_map.thumbstick_left_y,
                "right_x": self.fallback_input_map.thumbstick_right_x,
                "right_y": self.fallback_input_map.thumbstick_right_y,
                "trigger_left": self.fallback_input_map.trigger_left,
                "trigger_right": self.fallback_input_map.trigger_right,
            }
            self._button_indices = {
                "a": self.fallback_input_map.button_a,
                "b": self.fallback_input_map.button_b,
                "x": self.fallback_input_map.button_x,
                "y": self.fallback_input_map.button_y,
                "left_shoulder": self.fallback_input_map.button_left_shoulder,
                "right_shoulder": self.fallback_input_map.button_right_shoulder,
                "back": self.fallback_input_map.button_back,
                "start": self.fallback_input_map.button_start,
                "guide": self.fallback_input_map.button_guide,
                "left_stick": self.fallback_input_map.button_left_stick,
                "right_stick": self.fallback_input_map.button_right_stick,
            }

        # Reserved buttons.
        self._close_button_index = self._get_button_index(CLOSE_BUTTON)
        self._terminate_episode_button_index = self._get_button_index(TERMINATE_EPISODE_BUTTON)

        # Keep track of already mapped inputs.
        self._mapped_axis_indices: set[int] = set()
        self._mapped_hats: set[Literal["x", "y"]] = set()
        self._mapped_button_indices: set[int] = set()
        self._button_press_callbacks: dict[int, Callable[[], None]] = {}

        # Ensure device info is up-to-date before initializing mappings.
        pygame.event.pump()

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

    def bind_button_press(self, button: Button, callback: Callable[[], None]) -> None:
        """Bind a press callback for a button reserved by its mapping."""
        self._button_press_callbacks[self._get_button_index(button)] = callback

    def discard_pending_button_presses(self) -> None:
        """Discard old mapped presses while preserving other queued events in order."""
        import pygame

        down_event = pygame.CONTROLLERBUTTONDOWN if self._is_controller else pygame.JOYBUTTONDOWN
        instance_id = self._joystick.get_instance_id()
        for event in pygame.event.get():
            if not (
                event.type == down_event
                and event.instance_id == instance_id
                and event.button in self._button_press_callbacks
            ):
                pygame.event.post(event)

    def handle_button_event(self, event: pygame.Event) -> None:
        """Route mapped presses from this device to their callbacks."""
        import pygame

        down_event = pygame.CONTROLLERBUTTONDOWN if self._is_controller else pygame.JOYBUTTONDOWN
        if event.type != down_event or event.instance_id != self._joystick.get_instance_id():
            return
        callback = self._button_press_callbacks.get(event.button)
        if callback is not None:
            callback()

    def read_thumbstick(self, axis: ThumbstickAxis) -> float:
        """Returns the state of the thumbstick axis."""

        if self._is_controller:
            value = self._controller.get_axis(self._get_analog_index(axis))
            # Remap 16-bit signed integer to [-1.0, 1.0]
            limits = np.iinfo(np.int16)
            value /= limits.max if value >= 0 else -limits.min
            return value
        else:
            return self._joystick.get_axis(self._get_analog_index(axis))

    def read_trigger(self, axis: Trigger) -> float:
        """Returns the state of the trigger axis."""

        if self._is_controller:
            value = self._controller.get_axis(self._get_analog_index(axis))
            # Remap positive 16-bit signed integer to [0.0, 1.0]
            limits = np.iinfo(np.int16)
            value /= limits.max
            return value
        else:
            value = self._joystick.get_axis(self._get_analog_index(axis))
            # Remap [-1.0, 1.0] to [0.0, 1.0]
            value = (value + 1.0) / 2
            return value

    def read_hat(self, axis: Literal["x", "y"]) -> float:
        """Return the signed D-pad state for a horizontal or vertical axis."""

        if self._is_controller:
            import pygame

            if axis == "x":
                positive = pygame.CONTROLLER_BUTTON_DPAD_RIGHT
                negative = pygame.CONTROLLER_BUTTON_DPAD_LEFT
            else:
                positive = pygame.CONTROLLER_BUTTON_DPAD_UP
                negative = pygame.CONTROLLER_BUTTON_DPAD_DOWN
            return float(self._controller.get_button(positive)) - float(self._controller.get_button(negative))

        # The raw joystick fallback exposes its D-pad as one hat. Only one
        # hat is supported because the fallback map currently addresses a
        # single gamepad.
        hat_index = 0

        axis_index = 0 if axis == "x" else 1
        return self._joystick.get_hat(hat_index)[axis_index]

    def read_button(self, button: Button) -> bool:
        """Returns the state of the button."""

        if self._is_controller:
            return self._controller.get_button(self._get_button_index(button))
        else:
            return self._joystick.get_button(self._get_button_index(button))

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
        return self._axis_indices[axis.axis_id]

    def _get_button_index(self, button: Button) -> int:
        return self._button_indices[button.button_id]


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
        joystick = Joystick(fallback_input_map=self.cfg.fallback_input_map)
        if self.cfg.pause_button is not None:
            joystick.reserve_button(self.cfg.pause_button, self.cfg.joystick_naming_convention)
            joystick.bind_button_press(self.cfg.pause_button, self._toggle_pause)
        return JoystickMappingContext(
            naming_convention=self.cfg.joystick_naming_convention,
            joystick=joystick,
        )

    @override
    def reset(self) -> None:
        # A press queued before reset belongs to the previous episode. SDL
        # emits another button-down only after a release and a fresh press.
        self._context.joystick.discard_pending_button_presses()
        super().reset()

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
            else:
                self._context.joystick.handle_button_event(event)

        # Remaining mappings are handled by superclass.
        return super().get_action()

    @override
    def _get_reserved_info(self) -> Sequence[tuple[str, str]]:
        joystick = self._context.joystick
        naming_convention = self.cfg.joystick_naming_convention
        info = [
            ("Close application", joystick.get_close_button_name(naming_convention)),
            ("Terminate episode", joystick.get_terminate_episode_button_name(naming_convention)),
        ]
        if self.cfg.pause_button is not None:
            name = (
                self.cfg.pause_button.get_name(naming_convention)
                if joystick._is_controller
                else f"Button {joystick._get_button_index(self.cfg.pause_button)}"
            )
            info.append(("Resume simulation" if self._is_paused else "Pause simulation", name))
        return info

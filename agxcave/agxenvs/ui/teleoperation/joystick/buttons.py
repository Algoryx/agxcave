"""Module to map between button names and button values."""

from __future__ import annotations

from enum import Enum, auto

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .control_cfg import NamingConvention


class Button(Enum):
    """Button values for both Xbox and Playstation naming contentions."""

    # Xbox
    A = auto(), 0
    B = auto(), 1
    X = auto(), 2
    Y = auto(), 3
    LB = auto(), 4
    RB = auto(), 5
    BACK = auto(), 6  # Xbox 360
    VIEW = auto(), 6  # Xbox Series X
    START = auto(), 7  # Xbox 360
    MENU = auto(), 7  # Xbox Series X
    XBOX = auto(), 8  # Turns off wireless controller when held
    LS = auto(), 9
    RS = auto(), 10

    # Playstation
    CROSS = auto(), 0
    CIRCLE = auto(), 1
    TRIANGLE = auto(), 2
    SQUARE = auto(), 3
    L1 = auto(), 4
    R1 = auto(), 5
    # L2 = auto(), 6  # Not supported by pygame._sdl2.controller.Controller
    # R2 = auto(), 7  # Not supported by pygame._sdl2.controller.Controller
    SHARE = auto(), 8  # Playstation 4
    CREATE = auto(), 8  # Playstation 5
    OPTIONS = auto(), 9
    PS = auto(), 10  # Turns off wireless controller when held
    L3 = auto(), 11
    R3 = auto(), 12

    def __init__(self, _, button_index: int) -> None:
        self.controller_value = self._get_controller_value()
        self.joystick_value = button_index

    def get_name(self, naming_convention: NamingConvention = "Playstation 5") -> str:
        match naming_convention:
            case "Xbox 360":
                return self._get_xbox_360_name()

            case "Xbox Series X":
                return self._get_xbox_series_x_name()

            case "Playstation 4":
                return self._get_playstation_4_name()

            case "Playstation 5":
                return self._get_playstation_5_name()

            case _:
                raise ValueError(f"Unknown button naming convention: {naming_convention}")

    def _get_xbox_360_name(self) -> str:
        name = super().name
        match name:
            case "A" | "CROSS":
                return "A"
            case "B" | "CIRCLE":
                return "B"
            case "X" | "SQUARE":
                return "X"
            case "Y" | "TRIANGLE":
                return "Y"
            case "LB" | "L1":
                return "LB"
            case "RB" | "R1":
                return "RB"
            case "BACK" | "VIEW" | "SHARE" | "CREATE":
                return "Back"
            case "START" | "MENU" | "OPTIONS":
                return "Start"
            case "XBOX" | "PS":
                return "Xbox"
            case "LS" | "L3":
                return "LS"
            case "RS" | "R3":
                return "RS"

            case _:
                raise ValueError(f"Unknown axis name {name!r}")

    def _get_xbox_series_x_name(self) -> str:
        name = super().name
        match name:
            case "A" | "CROSS":
                return "A"
            case "B" | "CIRCLE":
                return "B"
            case "X" | "SQUARE":
                return "X"
            case "Y" | "TRIANGLE":
                return "Y"
            case "LB" | "L1":
                return "LB"
            case "RB" | "R1":
                return "RB"
            case "BACK" | "VIEW" | "SHARE" | "CREATE":
                return "View"
            case "START" | "MENU" | "OPTIONS":
                return "Menu"
            case "XBOX" | "PS":
                return "Xbox"
            case "LS" | "L3":
                return "LS"
            case "RS" | "R3":
                return "RS"

            case _:
                raise ValueError(f"Unknown axis name {name!r}")

    def _get_playstation_4_name(self) -> str:
        name = super().name
        match name:
            case "A" | "CROSS":
                return "Cross"
            case "B" | "CIRCLE":
                return "Circle"
            case "X" | "SQUARE":
                return "Square"
            case "Y" | "TRIANGLE":
                return "Triangle"
            case "LB" | "L1":
                return "L1"
            case "RB" | "R1":
                return "R1"
            case "BACK" | "VIEW" | "SHARE" | "CREATE":
                return "Share"
            case "START" | "MENU" | "OPTIONS":
                return "Options"
            case "XBOX" | "PS":
                return "PS"
            case "LS" | "L3":
                return "L3"
            case "RS" | "R3":
                return "R3"

            case _:
                raise ValueError(f"Unknown axis name {name!r}")

    def _get_playstation_5_name(self) -> str:
        name = super().name
        match name:
            case "A" | "CROSS":
                return "Cross"
            case "B" | "CIRCLE":
                return "Circle"
            case "X" | "SQUARE":
                return "Square"
            case "Y" | "TRIANGLE":
                return "Triangle"
            case "LB" | "L1":
                return "L1"
            case "RB" | "R1":
                return "R1"
            case "BACK" | "VIEW" | "SHARE" | "CREATE":
                return "Create"
            case "START" | "MENU" | "OPTIONS":
                return "Options"
            case "XBOX" | "PS":
                return "PS"
            case "LS" | "L3":
                return "L3"
            case "RS" | "R3":
                return "R3"

            case _:
                raise ValueError(f"Unknown axis name {name!r}")

    def _get_controller_value(self) -> int:
        """Returns constant used by pygame's unified controller API."""

        import pygame

        name = super().name

        match name:
            case "A" | "CROSS":
                return pygame.CONTROLLER_BUTTON_A
            case "B" | "CIRCLE":
                return pygame.CONTROLLER_BUTTON_B
            case "X" | "SQUARE":
                return pygame.CONTROLLER_BUTTON_X
            case "Y" | "TRIANGLE":
                return pygame.CONTROLLER_BUTTON_Y
            case "LB" | "L1":
                return pygame.CONTROLLER_BUTTON_LEFTSHOULDER
            case "RB" | "R1":
                return pygame.CONTROLLER_BUTTON_RIGHTSHOULDER
            case "BACK" | "VIEW" | "SHARE" | "CREATE":
                return pygame.CONTROLLER_BUTTON_BACK
            case "START" | "MENU" | "OPTIONS":
                return pygame.CONTROLLER_BUTTON_START
            case "XBOX" | "PS":
                return pygame.CONTROLLER_BUTTON_GUIDE
            case "LS" | "L3":
                return pygame.CONTROLLER_BUTTON_LEFTSTICK
            case "RS" | "R3":
                return pygame.CONTROLLER_BUTTON_RIGHTSTICK

            case _:
                raise ValueError(f"Unknown axis name {name!r}")


CLOSE_BUTTON = Button.START
"""Reserved button used to close the application."""
TERMINATE_EPISODE_BUTTON = Button.BACK
"""Reserved button used to terminate the episode."""

RESERVED_BUTTONS = (CLOSE_BUTTON, TERMINATE_EPISODE_BUTTON)

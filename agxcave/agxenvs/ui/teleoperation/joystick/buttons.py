"""Module to map between button names and button values."""

from __future__ import annotations

from enum import Enum, auto

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .control_cfg import NamingConvention


class Button(Enum):
    """Button values for both Xbox and Playstation naming contentions."""

    # Xbox
    A = auto(), "a", 0
    B = auto(), "b", 1
    X = auto(), "x", 2
    Y = auto(), "y", 3
    LB = auto(), "left_shoulder", 4
    RB = auto(), "right_shoulder", 5
    BACK = auto(), "back", 6  # Xbox 360
    VIEW = auto(), "back", 6  # Xbox Series X
    START = auto(), "start", 7  # Xbox 360
    MENU = auto(), "start", 7  # Xbox Series X
    XBOX = auto(), "guide", 8  # Turns off wireless controller when held
    LS = auto(), "left_stick", 9
    RS = auto(), "right_stick", 10

    # Playstation
    CROSS = auto(), "a", 0
    CIRCLE = auto(), "b", 1
    TRIANGLE = auto(), "y", 2
    SQUARE = auto(), "x", 3
    L1 = auto(), "left_shoulder", 4
    R1 = auto(), "right_shoulder", 5
    # L2 = auto(), 6  # Not supported by pygame._sdl2.controller.Controller
    # R2 = auto(), 7  # Not supported by pygame._sdl2.controller.Controller
    SHARE = auto(), "back", 8  # Playstation 4
    CREATE = auto(), "back", 8  # Playstation 5
    OPTIONS = auto(), "start", 9
    PS = auto(), "guide", 10  # Turns off wireless controller when held
    L3 = auto(), "left_stick", 11
    R3 = auto(), "right_stick", 12

    def __init__(self, _, button_id: str, fallback_button_index: int) -> None:
        self.button_id = button_id
        self.fallback_button_index = fallback_button_index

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


CLOSE_BUTTON = Button.START
"""Reserved button used to close the application."""
TERMINATE_EPISODE_BUTTON = Button.BACK
"""Reserved button used to terminate the episode."""

RESERVED_BUTTONS = (CLOSE_BUTTON, TERMINATE_EPISODE_BUTTON)

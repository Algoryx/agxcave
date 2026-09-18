"""Module to map between button names and button values."""

from __future__ import annotations

from enum import Enum, auto
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .control_cfg import NamingConvention


class AnalogAxis(Enum):
    """Analog axes using both Xbox and Playstation naming conventions."""

    # Xbox
    LS_X = auto(), 0
    LS_Y = auto(), 1
    RS_X = auto(), 3
    RS_Y = auto(), 4
    LT = auto(), 2
    RT = auto(), 5

    # PlayStation
    L3_X = auto(), 0
    L3_Y = auto(), 1
    R3_X = auto(), 3
    R3_Y = auto(), 4
    L2 = auto(), 2
    R2 = auto(), 5

    def __init__(self, _ ,axis_index: int) -> None:
        self.controller_value = self._get_controller_value()
        self.joystick_value = axis_index

    def get_name(self, naming_convention: NamingConvention = "Playstation 5") -> str:
        match naming_convention:
            case "Xbox 360" | "Xbox Series X":
                return self._get_xbox_name()

            case "Playstation 4" | "Playstation 5":
                return self._get_playstation_name()

            case _:
                raise ValueError(f"Unknown button naming convention: {naming_convention}")

    def _get_xbox_name(self) -> str:
        name = super().name
        match name:
            case "LS_X" | "L3_X":
                return "LS-x"
            case "LS_Y" | "L3_Y":
                return "LS-y"
            case "RS_X" | "R3_X":
                return "RS-x"
            case "RS_Y" | "R3_Y":
                return "RS-y"
            case "LT" | "L2":
                return "LT"
            case "RT" | "R2":
                return "RT"

            case _:
                raise ValueError(f"Unknown axis name {name!r}")

    def _get_playstation_name(self) -> str:
        name = super().name
        match name:
            case "LS_X" | "L3_X":
                return "L3-x"
            case "LS_Y" | "L3_Y":
                return "L3-y"
            case "RS_X" | "R3_X":
                return "R3-x"
            case "RS_Y" | "R3_Y":
                return "R3-y"
            case "LT" | "L2":
                return "L2"
            case "RT" | "R2":
                return "R2"

            case _:
                raise ValueError(f"Unknown axis name {name!r}")

    def _get_controller_value(self) -> int:
        """Returns constant used by pygame's unified controller API."""

        import pygame

        name = super().name

        match name:
            case "LS_X" | "L3_X":
                return pygame.CONTROLLER_AXIS_LEFTX
            case "LS_Y" | "L3_Y":
                return pygame.CONTROLLER_AXIS_LEFTY
            case "RS_X" | "R3_X":
                return pygame.CONTROLLER_AXIS_RIGHTX
            case "RS_Y" | "R3_Y":
                return pygame.CONTROLLER_AXIS_RIGHTY
            case "LT" | "L2":
                return pygame.CONTROLLER_AXIS_TRIGGERLEFT
            case "RT" | "R2":
                return pygame.CONTROLLER_AXIS_TRIGGERRIGHT

            case _:
                raise ValueError(f"Unknown axis name {name!r}")

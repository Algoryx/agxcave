"""Module to map between button names and button values."""

from __future__ import annotations

from enum import Enum, auto
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .control_cfg import NamingConvention


class ThumbstickAxis(Enum):
    """Thumbstick axes using both Xbox and Playstation naming conventions."""

    # Xbox
    LS_X = auto(), "left_x", 0
    LS_Y = auto(), "left_y", 1
    RS_X = auto(), "right_x", 3
    RS_Y = auto(), "right_y", 4

    # PlayStation
    L3_X = auto(), "left_x", 0
    L3_Y = auto(), "left_y", 1
    R3_X = auto(), "right_x", 3
    R3_Y = auto(), "right_y", 4

    def __init__(self, _, axis_id: str, fallback_axis_index: int) -> None:
        self.axis_id = axis_id
        self.fallback_axis_index = fallback_axis_index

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

            case _:
                raise ValueError(f"Unknown axis name {name!r}")

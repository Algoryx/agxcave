"""Module to map between button names and button values."""

from enum import IntEnum
from typing import Literal

NamingConvention = Literal["Xbox 360", "Xbox Series X", "Playstation 4", "Playstation 5"]


class Button(IntEnum):
    """Button values for both Xbox and Playstation naming contentions."""

    # Xbox naming convention
    A = 0
    B = 1
    Y = 2
    X = 3
    LB = 4
    RB = 5
    LT = 6
    RT = 7
    BACK = 8  # Xbox 360
    VIEW = 8  # Xbox Series X
    START = 9  # Xbox 360
    MENU = 9  # Xbox Series X
    LS = 11
    RS = 12

    # Playstation naming convention
    CROSS = 0
    CIRCLE = 1
    TRIANGLE = 2
    SQUARE = 3
    L1 = 4
    R1 = 5
    L2 = 6
    R2 = 7
    SHARE = 8  # Playstation 4
    CREATE = 8  # Playstation 5
    OPTIONS = 9
    L3 = 11
    R3 = 12


CLOSE_BUTTON = Button.START
"""Reserved button used to close the application."""
TERMINATE_EPISODE_BUTTON = Button.BACK
"""Reserved button used to terminate the episode."""

RESERVED_BUTTONS = (CLOSE_BUTTON, TERMINATE_EPISODE_BUTTON)


def get_button_names(naming_convention: NamingConvention = "Playstation 5") -> dict[int, str]:
    xbox_360 = {
        Button.A.value: "A",
        Button.B.value: "B",
        Button.Y.value: "Y",
        Button.X.value: "X",
        Button.LB.value: "LB",
        Button.RB.value: "RB",
        Button.LT.value: "LT",
        Button.RT.value: "RT",
        Button.BACK.value: "Back",
        Button.START.value: "Start",
        Button.LS.value: "LS",
        Button.RS.value: "RS",
    }
    xbox_series_x = xbox_360 | {Button.BACK.value: "View", Button.START.value: "Menu"}

    playstation_4 = {
        Button.CROSS.value: "Cross",
        Button.CIRCLE.value: "Circle",
        Button.TRIANGLE.value: "Triangle",
        Button.SQUARE.value: "Square",
        Button.L1.value: "L1",
        Button.R1.value: "R1",
        Button.L2.value: "L2",
        Button.R2.value: "R2",
        Button.SHARE.value: "Share",
        Button.OPTIONS.value: "Options",
        Button.L3.value: "L3",
        Button.R3.value: "R3",
    }
    playstation_5 = playstation_4 | {Button.SHARE.value: "Create"}

    match naming_convention:
        case "Xbox 360":
            return xbox_360

        case "Xbox Series X":
            return xbox_series_x

        case "Playstation 4":
            return playstation_4

        case "Playstation 5":
            return playstation_5

        case _:
            raise ValueError(f"Unknown button naming convention: {naming_convention}")

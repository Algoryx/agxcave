# Xbox naming convention
from typing import Literal

ButtonNamingConvention = Literal["Xbox 360", "Xbox Series X", "Playstation 4", "Playstation 5"]
button_naming_convention: ButtonNamingConvention = "Playstation 5"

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

CLOSE_BUTTON = START
TERMINATE_EPISODE_BUTTON = BACK

RESERVED_BUTTONS = (CLOSE_BUTTON, TERMINATE_EPISODE_BUTTON)


def get_button_names():
    xbox_360 = {
        A: "A",
        B: "B",
        Y: "Y",
        X: "X",
        LB: "LB",
        RB: "RB",
        LT: "LT",
        RT: "RT",
        BACK: "Back",
        START: "Start",
        LS: "LS",
        RS: "RS",
    }
    xbox_series_x = xbox_360 | {BACK: "View", START: "Menu"}

    playstation_4 = {
        CROSS: "Cross",
        CIRCLE: "Circle",
        TRIANGLE: "Triangle",
        SQUARE: "Square",
        L1: "L1",
        R1: "R1",
        L2: "L2",
        R2: "R2",
        SHARE: "Share",
        OPTIONS: "Options",
        L3: "L3",
        R3: "R3",
    }
    playstation_5 = playstation_4 | {SHARE: "Create"}

    match button_naming_convention:
        case "Xbox 360":
            return xbox_360

        case "Xbox Series X":
            return xbox_series_x

        case "Playstation 4":
            return playstation_4

        case "Playstation 5":
            return playstation_5

        case _:
            raise ValueError(f"Unknown button naming convention: {button_naming_convention}")

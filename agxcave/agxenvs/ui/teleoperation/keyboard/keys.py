"""Module to map between key names and key values."""

from enum import Enum
from typing import override

import agxSDK


class Key(Enum):
    """Mappable keys, a subset of all keyboard keys.

    More keys can be added but this covers most cases.
    """

    KEY_A = "A"
    KEY_B = "B"
    KEY_C = "C"
    KEY_D = "D"
    KEY_E = "E"
    KEY_F = "F"
    KEY_G = "G"
    KEY_H = "H"
    KEY_I = "I"
    KEY_J = "J"
    KEY_K = "K"
    KEY_L = "L"
    KEY_M = "M"
    KEY_N = "N"
    KEY_O = "O"
    KEY_P = "P"
    KEY_Q = "Q"
    KEY_R = "R"
    KEY_S = "S"
    KEY_T = "T"
    KEY_U = "U"
    KEY_V = "V"
    KEY_W = "W"
    KEY_X = "X"
    KEY_Y = "Y"
    KEY_Z = "Z"
    KEY_0 = "0"
    KEY_1 = "1"
    KEY_2 = "2"
    KEY_3 = "3"
    KEY_4 = "4"
    KEY_5 = "5"
    KEY_6 = "6"
    KEY_7 = "7"
    KEY_8 = "8"
    KEY_9 = "9"
    KEY_F1 = agxSDK.GuiEventListener.KEY_F1
    KEY_F2 = agxSDK.GuiEventListener.KEY_F2
    KEY_F3 = agxSDK.GuiEventListener.KEY_F3
    KEY_F4 = agxSDK.GuiEventListener.KEY_F4
    KEY_F5 = agxSDK.GuiEventListener.KEY_F5
    KEY_F6 = agxSDK.GuiEventListener.KEY_F6
    KEY_F7 = agxSDK.GuiEventListener.KEY_F7
    KEY_F8 = agxSDK.GuiEventListener.KEY_F8
    KEY_F9 = agxSDK.GuiEventListener.KEY_F9
    KEY_F10 = agxSDK.GuiEventListener.KEY_F10
    KEY_F11 = agxSDK.GuiEventListener.KEY_F11
    KEY_F12 = agxSDK.GuiEventListener.KEY_F12
    KEY_LEFT = agxSDK.GuiEventListener.KEY_Left
    KEY_RIGHT = agxSDK.GuiEventListener.KEY_Right
    KEY_UP = agxSDK.GuiEventListener.KEY_Up
    KEY_DOWN = agxSDK.GuiEventListener.KEY_Down
    KEY_PAGE_UP = agxSDK.GuiEventListener.KEY_Page_Up
    KEY_PAGE_DOWN = agxSDK.GuiEventListener.KEY_Page_Down
    KEY_END = agxSDK.GuiEventListener.KEY_End

    @property
    @override
    def name(self) -> str:
        """The name of the key."""

        name = super().name.removeprefix("KEY_")

        # A-Z, 0-9.
        if len(name) == 1:
            return name

        # F1-F12.
        if name[0] == "F" and name[1].isdigit():
            return name

        # Capitalize, e.g., LEFT becomes Left.
        return name[0] + name[1:].lower()

    @property
    @override
    def value(self) -> str | int:
        """The value of the key."""

        value = super().value

        match value:
            case int():
                # Don't format integers.
                return value

            case str():
                # agxSDK can only bind lowercase keys.
                return value.lower()

            case _:
                raise ValueError(f"Unknown value type of key {self.name}: {value} ({type(value)})")


CLOSE_KEY = Key.KEY_Q
"""Reserved button used to close the application."""
TERMINATE_EPISODE_KEY = Key.KEY_T
"""Reserved button used to terminate the episode."""
TOGGLE_ENABLED_KEY = Key.KEY_A
"""Reserved button used to toggle if teleoperation should override actions."""

RESERVED_KEYS = (CLOSE_KEY, TERMINATE_EPISODE_KEY, TOGGLE_ENABLED_KEY)

"""Module to map between key names and key values."""

import agxSDK

CLOSE_KEY = "q"
"""Reserved button used to close the application."""
TERMINATE_EPISODE_KEY = "t"
"""Reserved button used to terminate the episode."""
TOGGLE_ENABLED_KEY = "a"
"""Reserved button used to toggle if teleoperation should override actions."""

RESERVED_KEYS = (CLOSE_KEY, TERMINATE_EPISODE_KEY, TOGGLE_ENABLED_KEY)


def _initialize_special_key_name_lookup():
    """Initializes key value->name mapping for special keys.

    XXX: Parses the attributes of agxSDK.GuiEventListener to find the key names.
    """

    lookup: dict[int, str] = {}
    for attribute in dir(agxSDK.GuiEventListener):
        if not attribute.startswith("KEY_"):
            continue
        key_value = getattr(agxSDK.GuiEventListener, attribute)
        key_name = attribute.removeprefix("KEY_")
        lookup[key_value] = key_name
    return lookup


_SPECIAL_KEY_NAME_LOOKUP = _initialize_special_key_name_lookup()


def get_key_name(key: str | int) -> str | None:
    """Returns the key name, or None for invalid special keys."""

    if isinstance(key, str):
        return key.capitalize()

    key_name = _SPECIAL_KEY_NAME_LOOKUP.get(key)
    return key_name

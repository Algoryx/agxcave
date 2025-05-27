from dataclasses import dataclass, field, MISSING
from collections.abc import MutableSequence, MutableMapping, MutableSet

# --------------------------------------------------------------------------- #
# Wrapper around dataclasses to support mutable defaults and MISSING defaults
# --------------------------------------------------------------------------- #

_MUTABLE_TYPES = (list, dict, set)


from dataclasses import dataclass, field, MISSING
from collections.abc import MutableSequence, MutableMapping, MutableSet

def _process_mutable_types(cls):
    """Replace []/{} defaults with default_factory equivalents *preserving* the literal."""
    for name, value in list(vars(cls).items()):
        if name.startswith("__"):
            continue
        # for lists
        if isinstance(value, MutableSequence) and not isinstance(value, str):
            orig = value[:]  # make a shallow copy of your literal
            setattr(cls, name, field(default_factory=lambda orig=orig: orig.copy()))
        # for dicts
        elif isinstance(value, MutableMapping):
            orig = dict(value)
            setattr(cls, name, field(default_factory=lambda orig=orig: orig.copy()))
        # for sets
        elif isinstance(value, MutableSet):
            orig = set(value)
            setattr(cls, name, field(default_factory=lambda orig=orig: orig.copy()))


def _process_missing_defaults(cls):
    """
    Convert fields assigned MISSING to use a default_factory returning MISSING,
    so they become optional in __init__ and can be set in __post_init__.
    """
    annotations = getattr(cls, "__annotations__", {})
    for name, typ in annotations.items():
        # Only process if the class-level attribute is exactly MISSING
        if getattr(cls, name, None) is MISSING:
            # Create a field with default_factory returning MISSING
            setattr(
                cls,
                name,
                field(
                    default_factory=lambda _MISSING=MISSING: _MISSING,
                    kw_only=True,
                ),
            )


def configclass(cls, **kwargs):
    # First handle mutable defaults
    _process_mutable_types(cls)
    # Then transform MISSING defaults into default_factory fields
    _process_missing_defaults(cls)
    # Finally wrap with dataclass decorator
    return dataclass(eq=False, repr=False, kw_only=True, **kwargs)(cls)

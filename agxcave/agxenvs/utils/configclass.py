from dataclasses import dataclass, field, MISSING
from collections.abc import MutableSequence, MutableMapping, MutableSet

def _make_default_factory(orig):
    return lambda: orig.copy()

def _process_mutable_types(cls):
    for name, value in list(vars(cls).items()):
        if name.startswith("__"):
            continue
        if isinstance(value, MutableSequence) and not isinstance(value, str):
            orig = value[:]
            setattr(cls, name, field(default_factory=_make_default_factory(orig)))
        elif isinstance(value, MutableMapping):
            orig = dict(value)
            setattr(cls, name, field(default_factory=_make_default_factory(orig)))
        elif isinstance(value, MutableSet):
            orig = set(value)
            setattr(cls, name, field(default_factory=_make_default_factory(orig)))

def _process_missing_defaults(cls):
    annotations = getattr(cls, "__annotations__", {})
    for name in annotations:
        if not hasattr(cls, name):
            setattr(
                cls,
                name,
                field(default_factory=lambda: MISSING, kw_only=True)
            )
            
def configclass(cls, **kwargs):
    _process_mutable_types(cls)
    _process_missing_defaults(cls)
    cls = dataclass(eq=False, repr=False, kw_only=True, **kwargs)(cls)
    return cls
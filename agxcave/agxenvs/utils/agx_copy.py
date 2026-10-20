"""Python copying and pickling support for AGX value types."""

import copyreg

import agx


def _reduce_agx_value(value: agx.Quat | agx.Vec3):
    return type(value), tuple(value)


def register_agx_copy_handlers() -> None:
    """Copy AGX components instead of the underlying SWIG pointers."""
    copyreg.pickle(agx.Quat, _reduce_agx_value)
    copyreg.pickle(agx.Vec3, _reduce_agx_value)

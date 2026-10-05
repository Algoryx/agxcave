import agxOpenPLX


def get_agx_name(result: agxOpenPLX.LoadResult, path: str) -> str:
    """Returns the fully qualified name of an OpenPLX object.

    :param path: Dot-separated path relative model, e.g., `Body.B1_ObserverBase`
    """
    obj = result.scene().getObject(path)
    if obj is None:
        raise KeyError(f"No OpenPLX object found for {path!r}")
    return obj.getName()

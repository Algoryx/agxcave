"""Check optional extras before running commands that need them."""

from importlib.util import find_spec


def require_extra(extra: str, feature: str, *modules: str) -> None:
    """Exit with an install hint if any of ``modules`` from the ``extra`` optional dependencies is missing.

    Uses ``find_spec`` so the check does not import the (often heavy) backend.
    """
    missing = [module for module in modules if find_spec(module) is None]
    if missing:
        raise SystemExit(
            f"{feature} requires the '{extra}' extra (missing: {', '.join(missing)}).\n"
            f"Install it with `uv sync --extra {extra}` or `pip install 'agxcave[{extra}]'`."
        )

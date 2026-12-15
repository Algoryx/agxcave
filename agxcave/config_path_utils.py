"""Serialize bundled asset paths independently of the AGX Cave installation."""

from pathlib import Path, PurePosixPath

AGXCAVE_PACKAGE_PATH_PREFIX = "agxcave://"


def agxcave_package_root() -> Path:
    """Return the package directory containing AGX Cave's bundled assets."""
    return Path(__file__).resolve().parent


def serialize_config_path(path: str | Path) -> str:
    """Encode bundled AGX Cave assets independently of their install location."""
    path = Path(path)
    if not path.is_absolute():
        return str(path)

    try:
        relative_path = path.resolve().relative_to(agxcave_package_root())
    except ValueError:
        return str(path)

    return f"{AGXCAVE_PACKAGE_PATH_PREFIX}{relative_path.as_posix()}"


def deserialize_config_path(value: str) -> Path:
    """Resolve a serialized bundled-asset path in the current installation."""
    if not value.startswith(AGXCAVE_PACKAGE_PATH_PREFIX):
        return Path(value)

    relative_path = PurePosixPath(value.removeprefix(AGXCAVE_PACKAGE_PATH_PREFIX))
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError(f"Invalid bundled AGX Cave asset path: {value}")

    return agxcave_package_root().joinpath(*relative_path.parts)

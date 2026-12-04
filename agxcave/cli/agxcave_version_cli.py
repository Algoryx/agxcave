"""Find an AGXCave PyPI release whose external AGX requirement matches an installation."""

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from email.parser import BytesParser
from pathlib import Path
from urllib.request import urlopen

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

PYPI_PROJECT_URL = "https://pypi.org/pypi/agxcave/json"


class VersionResolutionError(RuntimeError):
    """AGX detection or compatible-release discovery failed."""


def _agx_version_at(root: Path) -> str | None:
    """Read an installation's version without loading native AGX libraries."""
    if not root.is_dir():
        return None
    header = root / "include" / "agx" / "agx_version.h"
    try:
        content = header.read_text(encoding="utf-8")
    except OSError:
        content = ""
    if content:
        parts = [
            re.search(rf"^#define\s+AGX_{part}_VERSION\s+(\d+)\s*$", content, re.MULTILINE)
            for part in ("GENERATION", "MAJOR", "MINOR", "PATCH")
        ]
        if all(parts):
            return ".".join(part[1] for part in parts if part is not None)
    match = re.fullmatch(r"AGX[-_](\d+\.\d+\.\d+(?:\.\d+)?)(?:[-_].*)?", root.name, re.IGNORECASE)
    return match[1] if match else None


def resolve_agx_version(explicit_version: str | None = None) -> str:
    """Prefer an explicit version, then the sourced installation or PATH."""
    if explicit_version is not None:
        if not re.fullmatch(r"\d+\.\d+\.\d+(?:\.\d+)?", explicit_version):
            raise VersionResolutionError("AGX version must have the form X.Y.Z or X.Y.Z.W, for example 2.42.3.1.")
        return explicit_version
    agx_dir = os.environ.get("AGX_DIR")
    if agx_dir:
        detected = _agx_version_at(Path(agx_dir).expanduser().resolve())
        if detected:
            return detected
    viewer = shutil.which("agxViewer")
    if viewer:
        for root in Path(viewer).resolve().parents:
            detected = _agx_version_at(root)
            if detected:
                return detected
    raise VersionResolutionError(
        "Could not detect the AGX Dynamics version from AGX_DIR or agxViewer on PATH. "
        "Source your AGX environment or pass --agx-version, for example --agx-version 2.42.3.1."
    )


def _download(url: str) -> bytes:
    try:
        with urlopen(url, timeout=15) as response:
            return response.read()
    except OSError as error:
        raise VersionResolutionError(f"Could not read PyPI release metadata from {url}: {error}") from error


def _supports_agx(metadata: bytes, agx_version: str) -> bool:
    """Require at least one applicable AGX declaration and satisfy all of them."""
    fields = BytesParser().parsebytes(metadata).get_all("Requires-External", [])
    requirements = []
    for field in fields:
        if not re.match(r"^agx(?:\s|\(|[<>=!~;]|$)", field, re.IGNORECASE):
            continue
        try:
            requirement = Requirement(field)
        except InvalidRequirement as error:
            raise VersionResolutionError(f"Invalid external AGX requirement in PyPI metadata: {field}") from error
        if canonicalize_name(requirement.name) == "agx" and (
            requirement.marker is None or requirement.marker.evaluate({"extra": ""})
        ):
            requirements.append(requirement)
    return bool(requirements) and all(Version(agx_version) in requirement.specifier for requirement in requirements)


def find_agxcave_version(agx_version: str, *, prereleases: bool = False) -> str:
    """Select the newest matching stable release, falling back to prereleases.

    With prereleases=True, choose the newest matching release of either kind.
    Inspect PEP 658 wheel metadata, not the large distribution archives. PyPI's
    release JSON does not expose Requires-External. Skip yanked files and releases
    without published wheel metadata or an applicable external AGX declaration.
    """
    agx_version = resolve_agx_version(agx_version)
    try:
        project = json.loads(_download(PYPI_PROJECT_URL))
    except ValueError as error:
        raise VersionResolutionError("PyPI returned invalid release JSON.") from error
    candidates = []
    for name, files in project["releases"].items():
        try:
            parsed = Version(name)
        except InvalidVersion:
            continue
        wheels = [
            file
            for file in files
            if file["packagetype"] == "bdist_wheel" and not file["yanked"] and file.get("core-metadata")
        ]
        if wheels:
            candidates.append((parsed, name, wheels))
    candidates.sort(key=lambda candidate: candidate[0], reverse=True)
    if not prereleases:
        # Stable sorting preserves version order within the two preference groups.
        candidates.sort(key=lambda candidate: candidate[0].is_prerelease)
    for _, name, wheels in candidates:
        for wheel in sorted(wheels, key=lambda wheel: wheel["filename"]):
            data = _download(wheel["url"] + ".metadata")
            advertised = wheel["core-metadata"]
            if (
                isinstance(advertised, dict)
                and "sha256" in advertised
                and hashlib.sha256(data).hexdigest() != advertised["sha256"]
            ):
                raise VersionResolutionError(f"PyPI metadata checksum mismatch for {wheel['filename']}.")
            metadata = BytesParser().parsebytes(data)
            if metadata["Name"] != "agxcave" or metadata["Version"] != name:
                raise VersionResolutionError(f"PyPI metadata identity mismatch for {wheel['filename']}.")
            if _supports_agx(data, agx_version):
                return name
    raise VersionResolutionError(
        f"No AGXCave PyPI release declares compatibility with AGX {agx_version}. "
        "Releases must publish wheel metadata with an applicable Requires-External: agx requirement."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agx-version", help="AGX version; otherwise detect from AGX_DIR or agxViewer on PATH.")
    parser.add_argument("--pre", action="store_true", help="Include prereleases when selecting the newest release.")
    args = parser.parse_args(argv)
    try:
        print(find_agxcave_version(resolve_agx_version(args.agx_version), prereleases=args.pre))
    except VersionResolutionError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

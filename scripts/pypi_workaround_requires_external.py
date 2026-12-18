"""PyPI packaging workaround for setuptools' external dependency metadata gap.

AGX is installed outside PyPI, and setuptools cannot emit Requires-External from
pyproject.toml configuration. This release-only wrapper adds that metadata to
setuptools' build outputs and updates the wheel's integrity hashes.

publish_pypi.py copies this file into the source archive as its build backend so
wheels rebuilt by consumers retain the external AGX requirement. Development
installs in the checkout continue to use setuptools directly.

PEP 725 proposes standardized external dependencies in pyproject.toml and new
metadata fields to replace Requires-External: https://peps.python.org/pep-0725/
It is currently a draft. Revisit this workaround when the proposal is finalized
and supported by setuptools and PyPI; migrating may make this wrapper unnecessary.
"""

import base64
import csv
import hashlib
import io
import shutil
import tarfile
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path

from packaging.requirements import Requirement
from setuptools import build_meta


def external_requirements(config: dict) -> list[str]:
    """Convert PEP 508 configuration into Requires-External values."""
    result = []
    for value in config["tool"]["agxcave"]["release"]["external-dependencies"]:
        requirement = Requirement(value)
        if requirement.url or requirement.extras:
            raise ValueError(f"External dependency must use a name and version, without URL or extras: {value}")
        field = requirement.name
        if requirement.specifier:
            field += f" ({requirement.specifier})"
        if requirement.marker:
            field += f"; {requirement.marker}"
        result.append(field)
    return result


def _configured_requirements() -> list[str]:
    with Path("pyproject.toml").open("rb") as stream:
        return external_requirements(tomllib.load(stream))


def add_external_metadata(data: bytes, requirements: list[str]) -> bytes:
    """Add headers without changing the existing metadata body or header folding."""
    existing = BytesParser().parsebytes(data).get_all("Requires-External", [])
    if existing:
        if existing != requirements:
            raise ValueError(f"Conflicting Requires-External metadata: {existing}")
        return data
    first_line = data.partition(b"\n")[0]
    newline = b"\r\n" if first_line.endswith(b"\r") else b"\n"
    headers, separator, body = data.partition(newline * 2)
    additions = b"".join(f"Requires-External: {value}".encode() + newline for value in requirements)
    return headers.rstrip(b"\r\n") + newline + additions + (newline + body if separator else b"")


def patch_wheel(path: Path, requirements: list[str]) -> None:
    """Update METADATA and its RECORD entry, streaming large asset members."""
    temporary = path.with_suffix(".tmp")
    try:
        with zipfile.ZipFile(path) as source, zipfile.ZipFile(temporary, "w") as target:
            metadata_name = next(name for name in source.namelist() if name.endswith(".dist-info/METADATA"))
            record_name = metadata_name.removesuffix("METADATA") + "RECORD"
            metadata = add_external_metadata(source.read(metadata_name), requirements)
            digest = base64.urlsafe_b64encode(hashlib.sha256(metadata).digest()).rstrip(b"=").decode()
            rows = list(csv.reader(io.StringIO(source.read(record_name).decode())))
            for row in rows:
                if row[0] == metadata_name:
                    row[1:] = [f"sha256={digest}", str(len(metadata))]
            record = io.StringIO(newline="")
            csv.writer(record).writerows(rows)
            for member in source.infolist():
                if member.filename == metadata_name:
                    target.writestr(member, metadata)
                elif member.filename == record_name:
                    target.writestr(member, record.getvalue().encode())
                else:
                    with source.open(member) as reader, target.open(member, "w") as writer:
                        shutil.copyfileobj(reader, writer)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def patch_sdist(path: Path, requirements: list[str]) -> None:
    """Update source metadata; the bundled backend preserves it on future builds."""
    temporary = path.with_suffix(".tmp")
    try:
        with tarfile.open(path, "r:gz") as source, tarfile.open(temporary, "w:gz") as target:
            for member in source:
                reader = source.extractfile(member) if member.isfile() else None
                if reader is not None:
                    with reader:
                        if member.name.endswith("/PKG-INFO"):
                            data = add_external_metadata(reader.read(), requirements)
                            member.size = len(data)
                            target.addfile(member, io.BytesIO(data))
                        else:
                            target.addfile(member, reader)
                else:
                    target.addfile(member)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    filename = build_meta.build_wheel(wheel_directory, config_settings, metadata_directory)
    patch_wheel(Path(wheel_directory) / filename, _configured_requirements())
    return filename


def build_sdist(sdist_directory, config_settings=None):
    filename = build_meta.build_sdist(sdist_directory, config_settings)
    patch_sdist(Path(sdist_directory) / filename, _configured_requirements())
    return filename


def prepare_metadata_for_build_wheel(metadata_directory, config_settings=None):
    directory = build_meta.prepare_metadata_for_build_wheel(metadata_directory, config_settings)
    path = Path(metadata_directory) / directory / "METADATA"
    path.write_bytes(add_external_metadata(path.read_bytes(), _configured_requirements()))
    return directory


get_requires_for_build_wheel = build_meta.get_requires_for_build_wheel
get_requires_for_build_sdist = build_meta.get_requires_for_build_sdist

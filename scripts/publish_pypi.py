# /// script
# requires-python = ">=3.12"
# dependencies = ["packaging>=24.2", "setuptools>=77", "tomlkit>=0.13", "twine>=6"]
# ///
"""Build AGX Cave's PyPI distributions; upload only when --publish is given.

Run with `uv run --script scripts/publish_pypi.py` to avoid installing AGX or
the learning dependencies. Only tracked working-tree files enter the build.

Work around two dependency packaging limitations in a temporary source copy:
exclude SafeRL's Git URL dependency, which PyPI rejects, and select pypi_workaround_requires_external.py
to emit the external AGX requirement, which setuptools cannot configure directly.
Rewrite relative README links to public GitHub URLs pinned to the release tag.
"""

import argparse
import base64
import csv
import hashlib
import io
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from email.message import Message
from email.parser import BytesParser
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import tomlkit
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version
from pypi_workaround_requires_external import external_requirements


class ReleaseError(Exception):
    """The checkout or artifacts are not ready for PyPI."""


def rewrite_readme_links(text: str, version: str) -> str:
    """Rewrite inline Markdown links, preserving code examples and external URLs."""
    repository = "Algoryx/agxcave"
    pattern = re.compile(
        r"(?P<fence>^```[^\n]*\n.*?^```[ \t]*$|^~~~[^\n]*\n.*?^~~~[ \t]*$)"
        r"|(?P<ticks>`+)[^`]*?(?P=ticks)"
        r"|(?P<label>!?\[[^\]\n]*\]\(\s*)(?P<target><[^>\n]+>|[^\s)]+)",
        re.MULTILINE | re.DOTALL,
    )

    def replace(match: re.Match[str]) -> str:
        if match.group("label") is None:
            return match.group()
        target = match.group("target")
        angled = target.startswith("<")
        url = target[1:-1] if angled else target
        parts = urlsplit(url)
        if parts.scheme or parts.netloc or not parts.path:
            return match.group()
        if match.group("label").startswith("!"):
            base = f"https://raw.githubusercontent.com/{repository}/{version}/"
        else:
            base = f"https://github.com/{repository}/blob/{version}/"
        absolute = urljoin(base, url.lstrip("/"))
        return match.group("label") + (f"<{absolute}>" if angled else absolute)

    return pattern.sub(replace, text)


def prepare_source(repo: Path, destination: Path) -> dict:
    """Stage tracked files and apply the release-only configuration."""
    files = (
        subprocess.run(["git", "ls-files", "--cached", "-z"], cwd=repo, check=True, capture_output=True)
        .stdout.decode()
        .split("\0")
    )
    for filename in dict.fromkeys(filter(None, files)):
        if filename == "uv.lock":
            # The checkout's lock includes SafeRL and is not the release's lock.
            continue
        source = repo / filename
        if source.is_symlink() or not source.is_file():
            raise ReleaseError(f"Expected a tracked regular file: {filename}")
        with source.open("rb") as stream:
            if stream.readline(128) in (
                b"version https://git-lfs.github.com/spec/v1\n",
                b"version https://git-lfs.github.com/spec/v1\r\n",
            ):
                raise ReleaseError(f"Unresolved Git LFS pointer: {filename}. Run git lfs pull first.")
        target = destination / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

    project_file = destination / "pyproject.toml"
    config = tomlkit.parse(project_file.read_text(encoding="utf-8"))
    project = config["project"]
    Version(project["version"])
    readme = destination / project["readme"]
    readme.write_text(rewrite_readme_links(readme.read_text(encoding="utf-8"), project["version"]), encoding="utf-8")
    release = config["tool"]["agxcave"]["release"]
    external_requirements(config)
    excluded = set(release["exclude-extras"])
    extras = project.get("optional-dependencies", {})
    for extra in excluded:
        extras.pop(extra, None)
    for values in extras.values():
        for index, value in enumerate(values):
            requirement = Requirement(value)
            if canonicalize_name(requirement.name) == canonicalize_name(project["name"]):
                requirement.extras -= excluded
                values[index] = str(requirement)
    dependencies = list(project.get("dependencies", []))
    for values in extras.values():
        dependencies.extend(values)
    for value in dependencies:
        if Requirement(value).url:
            raise ReleaseError(f"PyPI does not accept direct URL dependencies: {value}")

    backend = config["build-system"]
    if backend["build-backend"] != "setuptools.build_meta":
        raise ReleaseError("The release wrapper requires setuptools.build_meta.")
    backend["build-backend"] = "_agxcave_pypi_workaround_requires_external"
    backend["backend-path"] = ["."]
    backend["requires"].extend(["packaging>=24.2"])
    project_file.write_text(tomlkit.dumps(config), encoding="utf-8")
    shutil.copy2(
        Path(__file__).with_name("pypi_workaround_requires_external.py"),
        destination / "_agxcave_pypi_workaround_requires_external.py",
    )
    manifest = destination / "MANIFEST.in"
    with manifest.open("a", encoding="utf-8") as stream:
        stream.write("\ninclude _agxcave_pypi_workaround_requires_external.py\n")
    return tomllib.loads(project_file.read_text(encoding="utf-8"))


def validate_metadata(data: bytes, config: dict) -> Message:
    """Check release identity, external requirements, and published extras."""
    metadata = BytesParser().parsebytes(data)
    project = config["project"]
    if metadata["Name"] != project["name"] or metadata["Version"] != project["version"]:
        raise ReleaseError("Artifact name/version does not match pyproject.toml.")
    if metadata.get_all("Requires-External", []) != external_requirements(config):
        raise ReleaseError("Artifact Requires-External does not match release configuration.")
    expected_extras = {canonicalize_name(value) for value in project.get("optional-dependencies", {})}
    if set(metadata.get_all("Provides-Extra", [])) != expected_extras:
        raise ReleaseError("Artifact extras do not match the published extras.")
    excluded = set(config["tool"]["agxcave"]["release"]["exclude-extras"])
    for value in metadata.get_all("Requires-Dist", []):
        requirement = Requirement(value)
        if requirement.url:
            raise ReleaseError(f"Artifact contains a direct URL dependency: {value}")
        if canonicalize_name(requirement.name) == canonicalize_name(project["name"]) and requirement.extras & excluded:
            raise ReleaseError(f"Artifact still references excluded extras: {value}")
    return metadata


def validate_wheel(path: Path, config: dict) -> None:
    """Validate metadata and every wheel RECORD hash and length."""
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        metadata_names = [name for name in names if name.endswith(".dist-info/METADATA")]
        if len(metadata_names) != 1 or len(names) != len(set(names)):
            raise ReleaseError("Wheel must have one METADATA file and no duplicate members.")
        metadata_name = metadata_names[0]
        validate_metadata(archive.read(metadata_name), config)
        record_name = metadata_name.removesuffix("METADATA") + "RECORD"
        rows = list(csv.reader(io.StringIO(archive.read(record_name).decode())))
        if len(rows) != len(names) or {row[0] for row in rows} != set(names):
            raise ReleaseError("Wheel RECORD does not cover every member exactly once.")
        for name, digest, size in rows:
            if name == record_name:
                if digest or size:
                    raise ReleaseError("Wheel RECORD must not hash itself.")
                continue
            hasher = hashlib.sha256()
            with archive.open(name) as stream:
                while chunk := stream.read(1024 * 1024):
                    hasher.update(chunk)
            encoded = base64.urlsafe_b64encode(hasher.digest()).rstrip(b"=").decode()
            if digest != f"sha256={encoded}" or size != str(archive.getinfo(name).file_size):
                raise ReleaseError(f"Wheel RECORD mismatch for {name}")


def validate_sdist(path: Path, config: dict) -> None:
    with tarfile.open(path, "r:gz") as archive:
        members = archive.getmembers()
        metadata_files = [member for member in members if member.name.endswith("/PKG-INFO")]
        if not metadata_files:
            raise ReleaseError("Source archive has no PKG-INFO.")
        for member in metadata_files:
            stream = archive.extractfile(member)
            if stream is None:
                raise ReleaseError("Source archive PKG-INFO must be a regular file.")
            with stream:
                validate_metadata(stream.read(), config)
        root = Path(metadata_files[0].name).parts[0]
        if f"{root}/_agxcave_pypi_workaround_requires_external.py" not in archive.getnames():
            raise ReleaseError("Source archive is missing the release backend.")
        project_stream = archive.extractfile(f"{root}/pyproject.toml")
        if project_stream is None:
            raise ReleaseError("Source archive is missing pyproject.toml.")
        with project_stream:
            source_config = tomllib.loads(project_stream.read().decode())
        if source_config != config:
            raise ReleaseError("Source archive configuration does not match the staged project.")


def build_release(repo: Path) -> list[Path]:
    """Build in isolation, then replace dist/pypi with validated distributions."""
    output = repo / "dist" / "pypi"
    with tempfile.TemporaryDirectory(prefix="agxcave-release-") as temporary:
        source = Path(temporary) / "source"
        source.mkdir()
        config = prepare_source(repo, source)
        artifacts = Path(temporary) / "dist"
        # uv builds the wheel from the sdist by default, exercising the bundled backend.
        subprocess.run(
            ["uv", "build", "--no-sources", "--python", sys.executable, "--out-dir", str(artifacts), str(source)],
            cwd=source,
            check=True,
        )
        wheels = list(artifacts.glob("*.whl"))
        sdists = list(artifacts.glob("*.tar.gz"))
        if len(wheels) != 1 or len(sdists) != 1:
            raise ReleaseError("Expected exactly one wheel and one source archive.")
        validate_wheel(wheels[0], config)
        validate_sdist(sdists[0], config)
        distributions = sdists + wheels
        subprocess.run([sys.executable, "-m", "twine", "check", "--strict", *map(str, distributions)], check=True)
        if output.exists():
            shutil.rmtree(output)
        output.mkdir(parents=True, exist_ok=True)
        result = []
        for artifact in distributions:
            target = output / artifact.name
            shutil.copy2(artifact, target)
            result.append(target)
            print(f"Validated {target} ({target.stat().st_size / 1_000_000:.1f} MB)", flush=True)
        return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--publish", action="store_true", help="Upload validated artifacts to PyPI (default: build only)."
    )
    parser.add_argument(
        "--release-tag", default="", help="Require this tag to exactly match the project version (no v prefix)."
    )
    parser.add_argument(
        "--max-file-size-mb",
        type=float,
        default=200,
        help="PyPI project's per-file limit in decimal MB (default: 200, for organization-owned projects).",
    )
    args = parser.parse_args(argv)
    repo = Path(__file__).resolve().parents[1]
    try:
        if args.release_tag:
            config = tomllib.loads((repo / "pyproject.toml").read_text(encoding="utf-8"))
            version = config["project"]["version"]
            if args.release_tag != version:
                raise ReleaseError(f"Release tag {args.release_tag!r} does not match project version {version!r}.")
        artifacts = build_release(repo)
        oversized = [path for path in artifacts if path.stat().st_size > args.max_file_size_mb * 1_000_000]
        if oversized:
            raise ReleaseError(
                f"Artifacts exceed the {args.max_file_size_mb:g} MB per-file limit: "
                + ", ".join(path.name for path in oversized)
                + ". Request a PyPI limit increase or reduce bundled assets; validated files remain in the output directory."
            )
        if args.publish:
            subprocess.run(
                ["uv", "publish", "--publish-url", "https://upload.pypi.org/legacy/", *map(str, artifacts)], check=True
            )
        else:
            print("Build complete. Upload was not requested.")
    except (ReleaseError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Release failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

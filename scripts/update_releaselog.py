"""Move all pending `changes/*.md` entries into a new release entry in `releaselog.md`.

The release version defaults to the latest `x.y.z` git tag with the patch number bumped.
Change files are concatenated in alphabetical order under a `<version> (<date>):` header,
inserted at the top of `releaselog.md`, and removed with `git rm`. `releaselog.md` is staged.

Usage:
    uv run python scripts/update_releaselog.py [--version X.Y.Z[aN]] [--dry-run]
"""

from __future__ import annotations

import argparse
import datetime
import re
import subprocess
import sys
from pathlib import Path


RELEASELOG_HEADER = "# Releases\n"
VERSION_PATTERN = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")
ALPHA_VERSION_PATTERN = re.compile(r"^\d+\.\d+\.\d+a\d+$")


class UpdateReleaselogError(RuntimeError):
    pass


def _git(repo_root: Path, *args: str) -> str:
    result = subprocess.run(["git", *args], cwd=repo_root, check=True, capture_output=True, text=True)
    return result.stdout


def _version_key(version: str) -> tuple[int, int, int]:
    match = VERSION_PATTERN.match(version)
    if match is None:
        raise UpdateReleaselogError(f"Invalid version {version!r}; expected X.Y.Z")
    major, minor, patch = match.groups()
    return int(major), int(minor), int(patch)


def release_tags(repo_root: Path) -> list[str]:
    return [
        tag
        for tag in _git(repo_root, "tag", "--list").split()
        if VERSION_PATTERN.fullmatch(tag) or ALPHA_VERSION_PATTERN.fullmatch(tag)
    ]


def next_patch_version(tags: list[str]) -> str:
    tags = [tag for tag in tags if VERSION_PATTERN.fullmatch(tag)]
    if not tags:
        raise UpdateReleaselogError("No X.Y.Z git tags found; pass --version explicitly")
    major, minor, patch = max(_version_key(tag) for tag in tags)
    return f"{major}.{minor}.{patch + 1}"


def validate_change_entry(path: Path, text: str) -> list[str]:
    """Return problems with a change file's formatting; an empty list means it is valid."""
    errors = []
    lines = text.strip("\n").splitlines()
    if not lines:
        return [f"{path.name}: file is empty"]
    if not lines[0].startswith("  - "):
        errors.append(f"{path.name}:1: first line must start with '  - ' (two spaces, dash, space)")
    for number, line in enumerate(lines, start=1):
        if line.strip() and not line.startswith("  "):
            errors.append(f"{path.name}:{number}: line must be indented by at least two spaces")
        if line.lstrip().startswith(("#", "```")):
            errors.append(f"{path.name}:{number}: headings and code fences are not allowed")
    return errors


def collect_change_files(changes_dir: Path) -> list[Path]:
    return sorted(changes_dir.glob("*.md"), key=lambda path: path.name)


def build_release_entry(version: str, date: datetime.date, change_files: list[Path]) -> str:
    errors = []
    bodies = []
    for path in change_files:
        text = path.read_text(encoding="utf-8")
        errors.extend(validate_change_entry(path, text))
        bodies.append(text.strip("\n"))
    if errors:
        raise UpdateReleaselogError("Invalid change files:\n" + "\n".join(f"  {error}" for error in errors))
    return f"{version} ({date.isoformat()}):\n" + "\n".join(bodies) + "\n"


def insert_release_entry(releaselog: str, version: str, entry: str) -> str:
    if not releaselog.startswith(RELEASELOG_HEADER):
        raise UpdateReleaselogError(f"releaselog.md must start with {RELEASELOG_HEADER.strip()!r}")
    if re.search(rf"^{re.escape(version)}\b", releaselog, flags=re.MULTILINE):
        raise UpdateReleaselogError(f"releaselog.md already contains an entry for {version}")
    rest = releaselog.removeprefix(RELEASELOG_HEADER).lstrip("\n")
    return f"{RELEASELOG_HEADER}\n{entry}\n{rest}"


def update_releaselog(
    repo_root: Path, version: str | None = None, date: datetime.date | None = None, dry_run: bool = False
) -> str:
    """Merge change files into releaselog.md and git rm them. Returns the release entry."""
    changes_dir = repo_root / "changes"
    releaselog_path = repo_root / "releaselog.md"

    tags = release_tags(repo_root)
    if version is None:
        version = next_patch_version(tags)
    else:
        if not (VERSION_PATTERN.fullmatch(version) or ALPHA_VERSION_PATTERN.fullmatch(version)):
            raise UpdateReleaselogError(f"Invalid version {version!r}; expected X.Y.Z or X.Y.ZaN")
    if version in tags:
        raise UpdateReleaselogError(f"Git tag {version} already exists")

    change_files = collect_change_files(changes_dir)
    if not change_files:
        raise UpdateReleaselogError(f"No change files found in {changes_dir}")

    relative_paths = [path.relative_to(repo_root).as_posix() for path in change_files]
    tracked = set(_git(repo_root, "ls-files", "--", *relative_paths).splitlines())
    untracked = [path for path in relative_paths if path not in tracked]
    if untracked:
        raise UpdateReleaselogError("Change files are not tracked by git:\n" + "\n".join(f"  {p}" for p in untracked))

    entry = build_release_entry(version, date or datetime.date.today(), change_files)
    updated_releaselog = insert_release_entry(releaselog_path.read_text(encoding="utf-8"), version, entry)
    if dry_run:
        return entry

    original_releaselog = releaselog_path.read_text(encoding="utf-8")
    releaselog_path.write_text(updated_releaselog, encoding="utf-8")
    try:
        # --force: the change files may have staged or unstaged edits; their contents are now in releaselog.md.
        _git(repo_root, "rm", "--quiet", "--force", "--", *relative_paths)
    except subprocess.CalledProcessError as error:
        releaselog_path.write_text(original_releaselog, encoding="utf-8")
        raise UpdateReleaselogError(f"git rm failed; releaselog.md was restored:\n{error.stderr}") from error
    _git(repo_root, "add", "--", "releaselog.md")
    return entry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--version", help="Release version X.Y.Z or X.Y.ZaN (default: latest stable tag with patch bumped)"
    )
    parser.add_argument("--dry-run", action="store_true", help="Print the release entry without changing any files")
    args = parser.parse_args(argv)

    repo_root = Path(_git(Path.cwd(), "rev-parse", "--show-toplevel").strip())
    try:
        entry = update_releaselog(repo_root, version=args.version, dry_run=args.dry_run)
    except UpdateReleaselogError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(entry, end="")
    if not args.dry_run:
        print("\nUpdated releaselog.md and removed the change files (staged with git).")
    return 0


if __name__ == "__main__":
    sys.exit(main())

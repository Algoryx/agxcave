"""Check local Markdown links and heading anchors without importing AGX.

Checks inline links/images and reference definitions in the documentation and
repository entry points. External URLs and links inside fenced code are skipped.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit


INLINE_LINK = re.compile(r"\]\(<?([^\s)>]+)>?(?:\s+\"[^\"]*\")?\)")
REFERENCE_LINK = re.compile(r"^\s*\[[^\]]+\]:\s*<?([^\s>]+)>?")
HEADING = re.compile(r"^ {0,3}#{1,6}\s+(.+?)\s*#*\s*$")


def prose_lines(text: str) -> list[tuple[int, str]]:
    """Return numbered lines outside backtick and tilde fences."""
    lines = []
    fence_char = ""
    fence_length = 0
    for number, line in enumerate(text.splitlines(), 1):
        fence = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", line)
        if fence:
            marker, rest = fence.groups()
            if not fence_char:
                fence_char, fence_length = marker[0], len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_length and not rest.strip():
                fence_char = ""
            continue
        if not fence_char:
            lines.append((number, line))
    return lines


def heading_anchors(text: str) -> set[str]:
    """Compute GitHub-style anchors for ATX headings, including duplicates."""
    anchors: set[str] = set()
    for _, line in prose_lines(text):
        match = HEADING.match(line)
        if not match:
            continue
        title = re.sub(r"<[^>]+>", "", match.group(1))
        title = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", title)
        slug = re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")
        anchor = slug
        suffix = 0
        while anchor in anchors:
            suffix += 1
            anchor = f"{slug}-{suffix}"
        anchors.add(anchor)
    return anchors


def documentation_files(root: Path) -> list[Path]:
    entries = [root / name for name in ("README.md", "CONTRIBUTING.md", "AGENTS.md", "CLAUDE.md")]
    return [p for p in entries if p.exists()] + sorted((root / "docs").rglob("*.md"))


def check_links(paths: list[Path]) -> list[str]:
    errors = []
    anchors: dict[Path, set[str]] = {}
    for path in paths:
        for number, line in prose_lines(path.read_text()):
            targets = INLINE_LINK.findall(line)
            definition = REFERENCE_LINK.match(line)
            if definition:
                targets.append(definition.group(1))
            for target in targets:
                url = urlsplit(target)
                if url.scheme or url.netloc:
                    continue
                destination = (path.parent / unquote(url.path)).resolve() if url.path else path.resolve()
                if not destination.exists():
                    errors.append(f"{path}:{number}: missing file: {target}")
                elif url.fragment and destination.suffix == ".md":
                    if destination not in anchors:
                        anchors[destination] = heading_anchors(destination.read_text())
                    if unquote(url.fragment) not in anchors[destination]:
                        errors.append(f"{path}:{number}: missing heading: {target}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    paths = documentation_files(args.root)
    errors = check_links(paths)
    for error in errors:
        print(error)
    print(f"Checked {len(paths)} Markdown files; {len(errors)} local link errors.")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())

import datetime
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest


_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "update_releaselog.py"
_spec = importlib.util.spec_from_file_location("update_releaselog", _SCRIPT)
assert _spec is not None and _spec.loader is not None
update_releaselog_module = importlib.util.module_from_spec(_spec)
sys.modules["update_releaselog"] = update_releaselog_module
_spec.loader.exec_module(update_releaselog_module)

UpdateReleaselogError = update_releaselog_module.UpdateReleaselogError
update_releaselog = update_releaselog_module.update_releaselog

DATE = datetime.date(2026, 11, 18)
OLD_RELEASELOG = "# Releases\n\n0.1.26 (2026-10-30):\n  - Old entry.\n"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "--quiet")
    _git(tmp_path, "config", "user.email", "test@example.com")
    _git(tmp_path, "config", "user.name", "Test")
    (tmp_path / "releaselog.md").write_text(OLD_RELEASELOG)
    changes = tmp_path / "changes"
    changes.mkdir()
    (changes / ".gitkeep").write_text("")
    (changes / "fix-b.md").write_text("  - Fix B.\n")
    (changes / "feature-a.md").write_text("  - Add A.\n    - Breaking change: nested.\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "--quiet", "-m", "init")
    _git(tmp_path, "tag", "0.1.9")
    _git(tmp_path, "tag", "0.1.26")
    _git(tmp_path, "tag", "not-a-release")
    return tmp_path


def test_moves_changes_into_releaselog_and_git_removes_them(repo: Path):
    entry = update_releaselog(repo, date=DATE)

    expected_entry = "0.1.27 (2026-11-18):\n  - Add A.\n    - Breaking change: nested.\n  - Fix B.\n"
    assert entry == expected_entry
    assert (repo / "releaselog.md").read_text() == (
        "# Releases\n\n" + expected_entry + "\n0.1.26 (2026-10-30):\n  - Old entry.\n"
    )
    assert sorted(p.name for p in (repo / "changes").iterdir()) == [".gitkeep"]
    staged = _git(repo, "diff", "--cached", "--name-status").splitlines()
    assert sorted(staged) == ["D\tchanges/feature-a.md", "D\tchanges/fix-b.md", "M\treleaselog.md"]


@pytest.mark.parametrize("stage_edit", [True, False])
def test_removes_change_files_with_local_edits(repo: Path, stage_edit: bool):
    (repo / "changes" / "fix-b.md").write_text("  - Fix B, edited.\n")
    if stage_edit:
        _git(repo, "add", "changes/fix-b.md")

    update_releaselog(repo, date=DATE)

    assert "  - Fix B, edited.\n" in (repo / "releaselog.md").read_text()
    assert not (repo / "changes" / "fix-b.md").exists()
    assert "D\tchanges/fix-b.md" in _git(repo, "diff", "--cached", "--name-status").splitlines()


def test_explicit_version_and_dry_run_leave_files_unchanged(repo: Path):
    entry = update_releaselog(repo, version="0.2.0", date=DATE, dry_run=True)

    assert entry.startswith("0.2.0 (2026-11-18):\n")
    assert (repo / "releaselog.md").read_text() == OLD_RELEASELOG
    assert (repo / "changes" / "fix-b.md").exists()
    assert _git(repo, "status", "--porcelain") == ""


def test_rejects_existing_tag(repo: Path):
    with pytest.raises(UpdateReleaselogError, match="already exists"):
        update_releaselog(repo, version="0.1.26", date=DATE)


def test_alpha_release(repo: Path):
    entry = update_releaselog(repo, version="0.1.27a1", date=DATE)

    assert entry.startswith("0.1.27a1 (2026-11-18):\n")
    assert entry in (repo / "releaselog.md").read_text()
    assert sorted(p.name for p in (repo / "changes").iterdir()) == [".gitkeep"]


def test_rejects_existing_alpha_tag(repo: Path):
    _git(repo, "tag", "0.1.27a1")

    with pytest.raises(UpdateReleaselogError, match="already exists"):
        update_releaselog(repo, version="0.1.27a1", date=DATE)
    assert (repo / "releaselog.md").read_text() == OLD_RELEASELOG


def test_default_version_ignores_alpha_tags(repo: Path):
    _git(repo, "tag", "0.2.0a1")

    entry = update_releaselog(repo, date=DATE, dry_run=True)

    assert entry.startswith("0.1.27 (2026-11-18):\n")


@pytest.mark.parametrize("version", ["0.1", "0.1.27alpha1", "0.1.27a", "0.1.27a-1", "0.1.27a1\n"])
def test_rejects_invalid_versions(repo: Path, version: str):
    with pytest.raises(UpdateReleaselogError, match="Invalid version"):
        update_releaselog(repo, version=version, date=DATE)
    assert _git(repo, "status", "--porcelain") == ""


def test_rejects_unindented_entry_without_modifying_files(repo: Path):
    (repo / "changes" / "feature-bad.md").write_text("- Missing indent.\n    - nested\n")
    _git(repo, "add", ".")

    with pytest.raises(UpdateReleaselogError, match="feature-bad.md:1"):
        update_releaselog(repo, date=DATE)
    assert (repo / "releaselog.md").read_text() == OLD_RELEASELOG


def test_rejects_untracked_change_file(repo: Path):
    (repo / "changes" / "feature-new.md").write_text("  - New.\n")

    with pytest.raises(UpdateReleaselogError, match="not tracked"):
        update_releaselog(repo, date=DATE)
    assert (repo / "releaselog.md").read_text() == OLD_RELEASELOG


def test_rejects_empty_changes_dir(repo: Path):
    _git(repo, "rm", "--quiet", "changes/feature-a.md", "changes/fix-b.md")

    with pytest.raises(UpdateReleaselogError, match="No change files"):
        update_releaselog(repo, date=DATE)

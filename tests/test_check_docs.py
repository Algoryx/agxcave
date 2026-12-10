"""Exercise documentation checks without simulation dependencies."""

from pathlib import Path

from scripts.check_docs import check_links, documentation_files, heading_anchors
from agxcave.cli.create_project_cli import create_project, create_project_spec


def test_reports_broken_file_and_heading_but_accepts_encoded_paths(tmp_path: Path) -> None:
    target = tmp_path / "Other Page.md"
    target.write_text("# Valid heading\n")
    page = tmp_path / "index.md"
    page.write_text(
        "[works](Other%20Page.md#valid-heading)\n"
        "[bad heading](Other%20Page.md#missing)\n"
        "![bad image](missing.png)\n"
        "[web](https://example.com/missing#heading)\n"
    )

    errors = check_links([page])

    assert len(errors) == 2
    assert "missing heading: Other%20Page.md#missing" in errors[0]
    assert "missing file: missing.png" in errors[1]


def test_checks_local_anchors_and_reference_definitions_outside_fences(tmp_path: Path) -> None:
    page = tmp_path / "index.md"
    page.write_text(
        "# Start\n[local](#start)\n[missing]: missing.md\n"
        "````markdown\n```\n[example](ignored.md)\n````\n"
        "~~~\n[example](also-ignored.md)\n~~~\n[broken](#absent)\n"
    )

    errors = check_links([page])

    assert len(errors) == 2
    assert "missing file: missing.md" in errors[0]
    assert "missing heading: #absent" in errors[1]


def test_heading_anchors_handle_code_punctuation_and_duplicate_names() -> None:
    text = "# `ConfigBase.validate()`\n## Usage\n## Usage\n## Usage-1\n## [Usage](other.md)\n"

    assert heading_anchors(text) == {"configbasevalidate", "usage", "usage-1", "usage-1-1", "usage-2"}


def test_documentation_inventory_excludes_historical_work_notes(tmp_path: Path) -> None:
    (tmp_path / "docs" / "guides").mkdir(parents=True)
    (tmp_path / "_plan").mkdir()
    readme = tmp_path / "README.md"
    guide = tmp_path / "docs" / "guides" / "example.md"
    readme.touch()
    guide.touch()
    (tmp_path / "_plan" / "draft.md").touch()

    assert documentation_files(tmp_path) == [readme, guide]


def test_repository_documentation_links_resolve() -> None:
    root = Path(__file__).resolve().parents[1]
    errors = check_links(documentation_files(root))

    assert not errors, "Fix the following local links or target headings:\n" + "\n".join(errors)


def test_generated_project_readme_uses_canonical_documentation_paths(tmp_path: Path) -> None:
    spec = create_project_spec("PandaSandbox", output_dir=tmp_path)
    project_dir = create_project(spec)
    readme = (project_dir / "README.md").read_text()
    root = Path(__file__).resolve().parents[1]

    for path in ("docs/README.md", "docs/guides/getting_started.md", "docs/reference/cli.md"):
        assert f"`{path}`" in readme
        assert (root / path).is_file()

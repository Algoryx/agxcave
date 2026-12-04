"""Project generation uses PyPI releases and detects external AGX installations."""

import tomllib
from pathlib import Path

import pytest

from agxcave.cli import agxcave_version_cli as compatibility
from agxcave.cli import create_project_cli as cli


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch):
    monkeypatch.delenv("AGX_DIR", raising=False)
    monkeypatch.setattr(compatibility.shutil, "which", lambda command: None)
    monkeypatch.setattr(cli, "find_agxcave_version", lambda agx_version, **kwargs: "0.1.28a1")


def _write_agx_header(root: Path):
    header = root / "include" / "agx" / "agx_version.h"
    header.parent.mkdir(parents=True)
    header.write_text(
        "#define AGX_GENERATION_VERSION 2\n"
        "#define AGX_MAJOR_VERSION 42\n"
        "#define AGX_MINOR_VERSION 3\n"
        "#define AGX_PATCH_VERSION 1\n",
        encoding="utf-8",
    )


def test_detects_agx_version_from_header_in_unversioned_installation(monkeypatch, tmp_path):
    root = tmp_path / "installation"
    _write_agx_header(root)
    monkeypatch.setenv("AGX_DIR", str(root))
    assert cli.resolve_agx_version() == "2.42.3.1"


def test_header_takes_precedence_over_directory_name(monkeypatch, tmp_path):
    root = tmp_path / "AGX-2.41.3.0"
    _write_agx_header(root)
    monkeypatch.setenv("AGX_DIR", str(root))
    assert cli.resolve_agx_version() == "2.42.3.1"


def test_detects_version_from_installation_directory(monkeypatch, tmp_path):
    root = tmp_path / "AGX-2.42.3.1-ubuntu_26"
    root.mkdir()
    monkeypatch.setenv("AGX_DIR", str(root))
    assert cli.resolve_agx_version() == "2.42.3.1"


def test_detects_version_from_viewer_location_on_path(monkeypatch, tmp_path):
    root = tmp_path / "installation"
    _write_agx_header(root)
    viewer = root / "bin" / "agxViewer"
    viewer.parent.mkdir()
    viewer.touch()
    monkeypatch.setattr(compatibility.shutil, "which", lambda command: str(viewer))
    assert cli.resolve_agx_version() == "2.42.3.1"


def test_explicit_version_overrides_detected_version(monkeypatch, tmp_path):
    _write_agx_header(tmp_path)
    monkeypatch.setenv("AGX_DIR", str(tmp_path))
    assert cli.resolve_agx_version("2.43.0.0") == "2.43.0.0"


@pytest.mark.parametrize("value", ["", "2.42", "2.42.3.1.0", "../../2.42.3", "2.42.3\n"])
def test_invalid_manual_versions_are_rejected(value):
    with pytest.raises(compatibility.VersionResolutionError, match="AGX version must"):
        cli.resolve_agx_version(value)


def test_failed_detection_requests_parameter_without_prompting_or_creating_files(monkeypatch, tmp_path, capsys):
    def unexpected_prompt(prompt):
        pytest.fail("Version detection should fail before prompting")

    monkeypatch.setattr("builtins.input", unexpected_prompt)
    assert cli.main(["--output-dir", str(tmp_path)]) == 2
    assert "--agx-version 2.42.3.1" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("version", ["0.1.28a1", "0.2.0"])
def test_generated_project_pins_resolved_pypi_release_and_manual_agx_version(monkeypatch, tmp_path, capsys, version):
    monkeypatch.setattr(cli, "find_agxcave_version", lambda agx_version, **kwargs: version)
    assert cli.main(["PandaSandbox", "--output-dir", str(tmp_path), "--agx-version", "2.42.3.1"]) == 0
    project = tmp_path / "PandaSandbox"
    pyproject = (project / "pyproject.toml").read_text()
    config = tomllib.loads(pyproject)
    assert config["project"]["dependencies"] == [f"agxcave[learn]=={version}"]
    assert "tool" not in config or "uv" not in config["tool"]
    assert "git+" not in pyproject
    assert "AGX Dynamics >= 2.42.3.1" in pyproject
    assert config["project"]["entry-points"]["agxcave.tasks"] == {"pandasandbox": "pandasandbox"}
    assert (project / "pandasandbox" / "sb3_ppo_cfg.yaml").is_file()
    readme = (project / "README.md").read_text()
    assert "AGX-2.42.3.1/setup_env.bash" in readme
    assert "from PyPI" in readme
    assert "AGX Dynamics: >= 2.42.3.1" in capsys.readouterr().out


def test_automatic_detection_is_used_for_project_generation(monkeypatch, tmp_path):
    installation = tmp_path / "AGX"
    _write_agx_header(installation)
    monkeypatch.setenv("AGX_DIR", str(installation))
    assert cli.main(["PandaSandbox", "--output-dir", str(tmp_path), "--training-algorithm", "none"]) == 0
    project = tmp_path / "PandaSandbox"
    assert "AGX-2.42.3.1/setup_env.bash" in (project / "README.md").read_text()
    assert not (project / "pandasandbox" / "sb3_ppo_cfg.yaml").exists()

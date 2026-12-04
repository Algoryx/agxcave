"""Resolve AGX compatibility from small, verified PyPI wheel metadata files."""

import hashlib
import json

import pytest

from agxcave.cli import agxcave_version_cli as cli


@pytest.fixture
def pypi(monkeypatch):
    releases = {}
    metadata_files = {}
    requested = []

    def add(version, requirements=("agx (>=2.42.3.1)",), *, yanked=False):
        data = f"Metadata-Version: 2.4\nName: agxcave\nVersion: {version}\n".encode()
        data += b"".join(f"Requires-External: {value}\n".encode() for value in requirements)
        url = f"https://files.pythonhosted.org/packages/{version}/agxcave.whl"
        metadata_files[url + ".metadata"] = data
        releases[version] = [
            {
                "packagetype": "bdist_wheel",
                "filename": f"agxcave-{version}-py3-none-any.whl",
                "url": url,
                "yanked": yanked,
                "core-metadata": {"sha256": hashlib.sha256(data).hexdigest()},
            }
        ]

    def download(url):
        requested.append(url)
        if url == cli.PYPI_PROJECT_URL:
            return json.dumps({"releases": releases}).encode()
        assert url.endswith(".metadata"), "The resolver must not download distribution archives"
        return metadata_files[url]

    monkeypatch.setattr(cli, "_download", download)
    return add, releases, metadata_files, requested


def test_selects_newest_release_whose_minimum_agx_requirement_is_satisfied(pypi):
    add, _, _, requested = pypi
    add("0.1.8")
    add("0.1.9")
    add("0.1.10", ["agx (>=2.43.0.0)"])
    assert cli.find_agxcave_version("2.42.3.1") == "0.1.9"
    assert len(requested) == 3


def test_future_agx_versions_match_minimum_only_requirement(pypi):
    add, _, _, _ = pypi
    add("0.1.28a1")
    assert cli.find_agxcave_version("2.45.0.0") == "0.1.28a1"


def test_stable_releases_are_preferred_unless_pre_is_requested(pypi):
    add, _, _, _ = pypi
    add("0.1.9")
    add("0.2.0a1")
    assert cli.find_agxcave_version("2.42.3.1") == "0.1.9"
    assert cli.find_agxcave_version("2.42.3.1", prereleases=True) == "0.2.0a1"


def test_prereleases_are_used_when_no_stable_release_is_compatible(pypi):
    add, _, _, _ = pypi
    add("0.1.9", ["agx (<2.42.3)"])
    add("0.2.0a1")
    assert cli.find_agxcave_version("2.42.3.1") == "0.2.0a1"


def test_releases_with_missing_agx_metadata_or_yanked_files_are_skipped(pypi):
    add, _, _, requested = pypi
    add("0.1.8")
    add("0.1.9", ["libpng (>=1.5)"])
    add("0.1.10", yanked=True)
    assert cli.find_agxcave_version("2.42.3.1") == "0.1.8"
    assert not any("0.1.10" in url for url in requested)


def test_unknown_compatibility_is_not_assumed(pypi):
    add, _, _, _ = pypi
    add("0.1.28a1", [])
    with pytest.raises(cli.VersionResolutionError, match="No AGXCave PyPI release declares compatibility"):
        cli.find_agxcave_version("2.42.3.1")


def test_all_applicable_constraints_must_match(pypi):
    add, _, _, _ = pypi
    add("0.1.28a1", ["agx (>=2.42.3.1)", "agx (<2.43)"])
    with pytest.raises(cli.VersionResolutionError, match="No AGXCave"):
        cli.find_agxcave_version("2.43.0.0")


def test_inapplicable_environment_marker_does_not_establish_compatibility(pypi):
    add, _, _, _ = pypi
    add("0.1.28a1", ['agx (>=2.42.3.1); python_version < "2"'])
    with pytest.raises(cli.VersionResolutionError, match="No AGXCave"):
        cli.find_agxcave_version("2.42.3.1")


def test_checksum_mismatch_is_reported_instead_of_selecting_an_older_release(pypi):
    add, _, metadata_files, _ = pypi
    add("0.1.9")
    add("0.1.10")
    url = next(url for url in metadata_files if "0.1.10" in url)
    metadata_files[url] += b"tampered\n"
    with pytest.raises(cli.VersionResolutionError, match="checksum mismatch"):
        cli.find_agxcave_version("2.42.3.1")


def test_standalone_command_prints_only_selected_version(pypi, capsys):
    add, _, _, _ = pypi
    add("0.1.28a1")
    assert cli.main(["--agx-version", "2.42.3.1"]) == 0
    assert capsys.readouterr().out == "0.1.28a1\n"


def test_network_error_is_actionable_and_does_not_create_project(monkeypatch, tmp_path, capsys):
    from agxcave.cli import create_project_cli

    def unavailable(url):
        raise cli.VersionResolutionError("Could not read PyPI release metadata: network unavailable")

    monkeypatch.setattr(cli, "_download", unavailable)
    assert create_project_cli.main(["Sandbox", "--output-dir", str(tmp_path), "--agx-version", "2.42.3.1"]) == 2
    assert "network unavailable" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []

"""Exercise the release contract without AGX or learning dependencies."""

import importlib.util
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from email.message import Message
from email.parser import BytesParser
from pathlib import Path

import pytest


def _load_script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


backend = _load_script("pypi_workaround_requires_external")
release = _load_script("publish_pypi")

PROJECT = """\
[project]
name = "agxcave"
version = "0.1.28a1"
description = "Tiny release fixture"
readme = "README.md"
requires-python = ">=3.12"
dependencies = ["packaging>=24.2"]

[project.optional-dependencies]
sb3 = ["numpy>=1.26"]
lerobot = ["packaging>=24.2"]
saferl = ["safe-rl-lib @ git+https://example.com/safe_rl.git"]
learn = ["agxcave[sb3,lerobot,saferl]"]

[tool.agxcave.release]
external-dependencies = ["agx>=2.42.3.1"]
exclude-extras = ["saferl"]

[tool.setuptools.packages.find]
include = ["agxcave*"]

[build-system]
requires = ["setuptools>=77"]
build-backend = "setuptools.build_meta"
"""


@pytest.fixture
def repo(tmp_path):
    path = tmp_path / "repo"
    path.mkdir()
    (path / "pyproject.toml").write_text(PROJECT, encoding="utf-8")
    (path / "README.md").write_text("# Fixture\n\nAGX is installed separately.\n", encoding="utf-8")
    (path / "uv.lock").write_text("development-only-lock\n", encoding="utf-8")
    (path / "agxcave").mkdir()
    (path / "agxcave" / "__init__.py").write_text('"""Fixture."""\n', encoding="utf-8")
    subprocess.run(["git", "init", "--quiet", str(path)], check=True)
    subprocess.run(["git", "add", "."], cwd=path, check=True)
    return path


def _stage(repo, tmp_path):
    source = tmp_path / "staged"
    source.mkdir()
    return source, release.prepare_source(repo, source)


def test_staging_omits_saferl_but_preserves_checkout_and_working_tree_edits(repo, tmp_path):
    original = (repo / "pyproject.toml").read_bytes()
    (repo / "README.md").write_text("# Current working-tree version\n", encoding="utf-8")
    (repo / "untracked-secret.txt").write_text("do not package", encoding="utf-8")
    source, config = _stage(repo, tmp_path)

    assert (repo / "pyproject.toml").read_bytes() == original
    assert (source / "README.md").read_text() == "# Current working-tree version\n"
    assert not (source / "untracked-secret.txt").exists()
    assert not (source / "uv.lock").exists()
    extras = config["project"]["optional-dependencies"]
    assert set(extras) == {"learn", "sb3", "lerobot"}
    assert extras["learn"] == ["agxcave[lerobot,sb3]"]
    assert config["project"]["version"] == "0.1.28a1"
    assert config["build-system"]["build-backend"] == "_agxcave_pypi_workaround_requires_external"
    assert backend.external_requirements(config) == ["agx (>=2.42.3.1)"]


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"], ids=["lf", "crlf"])
def test_staging_rejects_lfs_pointers(repo, tmp_path, newline):
    pointer = newline.join(
        (b"version https://git-lfs.github.com/spec/v1", b"oid sha256:" + b"a" * 64, b"size 100", b"")
    )
    (repo / "agxcave" / "__init__.py").write_bytes(pointer)
    with pytest.raises(release.ReleaseError, match="git lfs pull"):
        _stage(repo, tmp_path)


def test_staging_rewrites_readme_links_without_changing_checkout(repo, tmp_path):
    original = "[Getting started](docs/getting_started.md#installation)\n![Overview](docs/figs/agxcave3.svg)\n"
    (repo / "README.md").write_text(original, encoding="utf-8")
    source, _ = _stage(repo, tmp_path)

    assert (repo / "README.md").read_text(encoding="utf-8") == original
    assert (source / "README.md").read_text(encoding="utf-8") == (
        "[Getting started](https://github.com/Algoryx/agxcave/blob/0.1.28a1/docs/getting_started.md#installation)\n"
        "![Overview](https://raw.githubusercontent.com/Algoryx/agxcave/0.1.28a1/docs/figs/agxcave3.svg)\n"
    )


@pytest.mark.parametrize(
    ("markdown", "expected"),
    [
        ("[Guide](./docs/guide.md)", "[Guide](https://github.com/Algoryx/agxcave/blob/0.1.28a1/docs/guide.md)"),
        (
            '[Guide](<docs/guide.md#setup> "Guide title")',
            '[Guide](<https://github.com/Algoryx/agxcave/blob/0.1.28a1/docs/guide.md#setup> "Guide title")',
        ),
        ("[AGX](https://www.algoryx.se/technology/)", None),
        ("![Image](https://example.com/image.png)", None),
        ("[Contact](mailto:team@example.com)", None),
        ("[Host](//example.com/docs)", None),
        ("[Section](#resources)", None),
        ("`[Example](docs/example.md)`", None),
        ("```markdown\n[Example](docs/example.md)\n```", None),
        ("~~~markdown\n![Example](docs/example.png)\n~~~", None),
    ],
)
def test_readme_link_rewriting_preserves_markdown(markdown, expected):
    result = release.rewrite_readme_links(markdown, "0.1.28a1")
    assert result == (markdown if expected is None else expected)
    assert release.rewrite_readme_links(result, "0.1.28a1") == result


def test_staging_rejects_other_direct_url_dependencies(repo, tmp_path):
    path = repo / "pyproject.toml"
    path.write_text(PROJECT.replace('"numpy>=1.26"', '"numpy @ https://example.com/numpy.whl"'), encoding="utf-8")
    with pytest.raises(release.ReleaseError, match="direct URL dependencies"):
        _stage(repo, tmp_path)


@pytest.mark.parametrize("value", ["agx[extra]>=2.42.3.1", "agx @ https://example.com/agx.whl"])
def test_external_requirements_reject_extras_and_urls(value):
    config = tomllib.loads(PROJECT)
    config["tool"]["agxcave"]["release"]["external-dependencies"] = [value]
    with pytest.raises(ValueError, match="without URL or extras"):
        backend.external_requirements(config)


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"], ids=["lf", "crlf"])
def test_external_metadata_preserves_readme_and_is_idempotent(newline):
    readme = newline.join((b"# README", b"Requires-External is explained here.", b""))
    data = newline.join((b"Metadata-Version: 2.4", b"Name: agxcave", b"", readme))
    result = backend.add_external_metadata(data, ["agx (>=2.42.3.1)"])
    parsed = BytesParser().parsebytes(result)
    assert parsed.get_all("Requires-External") == ["agx (>=2.42.3.1)"]
    assert result.partition(newline * 2)[2] == readme
    assert backend.add_external_metadata(result, ["agx (>=2.42.3.1)"]) == result
    with pytest.raises(ValueError, match="Conflicting"):
        backend.add_external_metadata(result, ["agx (>=3)"])


def _run_hook(source, hook, output, *extra):
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                f"import sys; import _agxcave_pypi_workaround_requires_external as backend; backend.{hook}(*sys.argv[1:])"
            ),
            str(output),
            *map(str, extra),
        ],
        cwd=source,
        check=True,
        capture_output=True,
        text=True,
    )


def _text_payload(metadata: Message) -> str:
    payload = metadata.get_payload()
    if not isinstance(payload, str):
        pytest.fail("Package metadata payload must be text")
    return payload.strip()


def test_source_wheel_prepared_metadata_and_rebuilt_wheel_keep_release_contract(repo, tmp_path):
    (repo / "README.md").write_text("[Guide](docs/getting_started.md)\n", encoding="utf-8")
    source, config = _stage(repo, tmp_path)
    expected_readme = (source / "README.md").read_text(encoding="utf-8").strip()
    assert expected_readme == "[Guide](https://github.com/Algoryx/agxcave/blob/0.1.28a1/docs/getting_started.md)"
    dist = tmp_path / "dist"
    dist.mkdir()
    _run_hook(source, "build_sdist", dist)
    sdist = next(dist.glob("*.tar.gz"))
    release.validate_sdist(sdist, config)

    prepared = tmp_path / "metadata"
    prepared.mkdir()
    _run_hook(source, "prepare_metadata_for_build_wheel", prepared)
    prepared_path = next(prepared.glob("*.dist-info/METADATA"))
    metadata = release.validate_metadata(prepared_path.read_bytes(), config)
    assert _text_payload(metadata) == expected_readme
    _run_hook(source, "build_wheel", dist)
    wheel = next(dist.glob("*.whl"))
    release.validate_wheel(wheel, config)
    # Modifying METADATA after building must be detected through RECORD.
    with zipfile.ZipFile(wheel) as archive:
        members = [(member, archive.read(member.filename)) for member in archive.infolist()]
        metadata_name = next(name for name in archive.namelist() if name.endswith(".dist-info/METADATA"))
        assert _text_payload(BytesParser().parsebytes(archive.read(metadata_name))) == expected_readme
    with zipfile.ZipFile(wheel, "w") as archive:
        for member, data in members:
            if member.filename.endswith(".dist-info/METADATA"):
                data += b"Tampered README\n"
            archive.writestr(member, data)
    with pytest.raises(release.ReleaseError, match="RECORD mismatch"):
        release.validate_wheel(wheel, config)

    extracted = tmp_path / "extracted"
    with tarfile.open(sdist) as archive:
        archive.extractall(extracted, filter="data")
    assert (next(extracted.iterdir()) / "README.md").read_text(encoding="utf-8").strip() == expected_readme
    rebuilt = tmp_path / "rebuilt"
    rebuilt.mkdir()
    _run_hook(next(extracted.iterdir()), "build_wheel", rebuilt)
    rebuilt_wheel = next(rebuilt.glob("*.whl"))
    release.validate_wheel(rebuilt_wheel, config)
    with zipfile.ZipFile(rebuilt_wheel) as archive:
        assert _text_payload(BytesParser().parsebytes(archive.read(metadata_name))) == expected_readme


@pytest.mark.parametrize("failure", [None, "build", "validation"])
def test_output_is_replaced_only_after_successful_build_and_validation(repo, monkeypatch, failure):
    output = repo / "dist" / "pypi"
    output.mkdir(parents=True)
    stale = output / "old.whl"
    stale.write_bytes(b"old")
    real_run = subprocess.run

    def run(command, **kwargs):
        if command[:2] != ["uv", "build"]:
            return real_run(command, **kwargs)
        if failure == "build":
            raise subprocess.CalledProcessError(1, command)
        artifacts = Path(command[command.index("--out-dir") + 1])
        artifacts.mkdir()
        # Build a real tiny distribution without network access or build isolation.
        for hook in ["build_sdist", "build_wheel"]:
            real_run(
                [
                    sys.executable,
                    "-c",
                    (
                        f"import sys; import _agxcave_pypi_workaround_requires_external as backend; backend.{hook}(sys.argv[1])"
                    ),
                    str(artifacts),
                ],
                cwd=kwargs["cwd"],
                check=True,
                capture_output=True,
            )
        if failure == "validation":
            # An invalid source archive must not replace the previous release files.
            next(artifacts.glob("*.tar.gz")).write_bytes(b"invalid archive")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(release.subprocess, "run", run)
    if failure:
        error = subprocess.CalledProcessError if failure == "build" else tarfile.ReadError
        with pytest.raises(error):
            release.build_release(repo)
        assert stale.read_bytes() == b"old"
    else:
        artifacts = release.build_release(repo)
        assert not stale.exists()
        assert {path.name for path in output.iterdir()} == {
            "agxcave-0.1.28a1.tar.gz",
            "agxcave-0.1.28a1-py3-none-any.whl",
        }
        assert {path.parent for path in artifacts} == {output}


@pytest.mark.parametrize("publish", [False, True])
def test_upload_requires_explicit_flag_and_uses_only_validated_files(monkeypatch, tmp_path, publish):
    artifact = tmp_path / "agxcave.whl"
    artifact.write_bytes(b"validated")
    monkeypatch.setattr(release, "build_release", lambda repo: [artifact])
    commands = []
    monkeypatch.setattr(release.subprocess, "run", lambda command, **kwargs: commands.append(command))
    assert release.main(["--publish"] if publish else []) == 0
    assert commands == (
        [["uv", "publish", "--publish-url", "https://upload.pypi.org/legacy/", str(artifact)]] if publish else []
    )


def test_size_failure_prevents_upload_and_keeps_artifacts(monkeypatch, tmp_path):
    artifact = tmp_path / "agxcave.whl"
    artifact.write_bytes(b"validated")
    monkeypatch.setattr(release, "build_release", lambda repo: [artifact])
    commands = []
    monkeypatch.setattr(release.subprocess, "run", lambda command, **kwargs: commands.append(command))
    assert release.main(["--publish", "--max-file-size-mb", "0"]) == 1
    assert commands == []
    assert artifact.read_bytes() == b"validated"


@pytest.mark.parametrize("tag", ["0.1.28a1", "0.1.28", "v0.1.28a1", "terrain-wheel-improvements", ""])
def test_release_tag_must_match_before_build_or_upload(repo, monkeypatch, capsys, tag):
    monkeypatch.setattr(release, "__file__", str(repo / "scripts" / "publish_pypi.py"))
    builds = []

    def build(path):
        builds.append(path)
        return []

    monkeypatch.setattr(release, "build_release", build)
    uploads = []
    monkeypatch.setattr(release.subprocess, "run", lambda command, **kwargs: uploads.append(command))
    matches = tag in {"", "0.1.28a1"}
    assert release.main(["--release-tag", tag, "--publish"]) == (0 if matches else 1)
    assert builds == ([repo] if matches else [])
    assert len(uploads) == (1 if matches else 0)
    if not matches:
        assert "does not match project version" in capsys.readouterr().err

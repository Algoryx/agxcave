"""Check task discovery, policy launch commands, and reproducible documentation."""

import argparse
import json
import os
from pathlib import Path
import shlex
import struct
import subprocess
import sys
import tomllib
from zipfile import ZipFile

from gymnasium.envs.registration import EnvSpec
import pytest

from agxcave.cli.play import play_cli
from scripts.check_docs import check_links
from scripts.generate_task_catalogue import (
    CATALOGUE,
    DESCRIPTIONS,
    REPOSITORY,
    capture_screenshots,
    collect_tasks,
    discover_policies,
    render_catalogue,
    screenshot_path,
    update_catalogue,
)


@pytest.fixture
def catalogue_root(tmp_path: Path) -> Path:
    (tmp_path / DESCRIPTIONS).parent.mkdir(parents=True)
    (tmp_path / DESCRIPTIONS).write_text('[tasks]\n"agxcave/Demo-v0" = "Move a robot toward a target."\n')
    source = tmp_path / "agxcave/agxtasks/demo.py"
    source.parent.mkdir(parents=True)
    source.write_text("class DemoEnvCfg: pass\n")
    return tmp_path


def task_spec(task_id: str = "agxcave/Demo-v0") -> EnvSpec:
    return EnvSpec(
        id=task_id,
        entry_point="agxcave.agxenvs:ManagerBasedEnv",
        kwargs={
            "env_cfg_entry_point": "agxcave.agxtasks.demo:DemoEnvCfg",
            "sb3_ppo_cfg_entry_point": "agxcave.agxtasks.agents:ppo.yaml",
            "teleoperation_cfg_entry_point": "agxcave.agxtasks.teleoperation",
        },
    )


def write_sb3_checkpoint(path: Path, algorithm: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w") as archive:
        archive.writestr("data", json.dumps({"clip_range" if algorithm == "PPO" else "target_entropy": 0.2}))


def test_collects_variants_in_order_and_excludes_external_providers(catalogue_root: Path) -> None:
    external = EnvSpec(id="agxcave/External-v0", kwargs={"env_cfg_entry_point": "my_project.tasks:EnvCfg"})
    tasks = collect_tasks([task_spec("agxcave/Demo-v1"), external, task_spec()], catalogue_root)

    assert [task.id for task in tasks] == ["agxcave/Demo-v0", "agxcave/Demo-v1"]
    assert tasks[0].description == "Move a robot toward a target."
    assert "DemoEnvCfg" in tasks[1].description  # Newly registered tasks appear before a summary is written.
    assert tasks[0].learning == ("SB3 PPO",)
    assert "../../agxcave/agxtasks/demo.py" in tasks[0].config
    assert tasks[0].policies == ()


def test_discovers_each_policy_and_generates_valid_cli_commands(catalogue_root: Path) -> None:
    directory = catalogue_root / "pretrained/agxcave/Demo-v0"
    write_sb3_checkpoint(directory / "sb3/final_model.zip", "PPO")
    write_sb3_checkpoint(directory / "sb3/other run/sac.zip", "SAC")
    (directory / "sb3/vec_normalize.pkl").touch()
    checkpoint = directory / "lerobot/checkpoints/last/pretrained_model"
    checkpoint.mkdir(parents=True)
    (checkpoint / "config.json").write_text('{"type": "act"}')
    (checkpoint / "model.safetensors").touch()
    # A configuration without policy weights is not a runnable checkpoint.
    (directory / "lerobot/config.json").write_text("{}")

    policies = discover_policies(catalogue_root, "agxcave/Demo-v0")

    assert [policy.label for policy in policies] == ["LeRobot", "SB3 PPO", "SB3 SAC"]
    parser = argparse.ArgumentParser()
    play_cli.configure_parser(parser)
    for policy in policies:
        command = shlex.split(policy.command)
        assert command[:4] == ["uv", "run", "agxcave", "play"]
        args = parser.parse_args(command[4:])
        assert args.task == "agxcave/Demo-v0"
        if policy.label.startswith("SB3"):
            assert args.algorithm == policy.label.split()[1]
            assert (catalogue_root / args.model_path).is_file()
        else:
            assert (catalogue_root / args.path / "model.safetensors").is_file()


def test_lfs_pointer_reports_how_to_fetch_policy(catalogue_root: Path) -> None:
    path = catalogue_root / "pretrained/agxcave/Demo-v0/sb3/final_model.zip"
    path.parent.mkdir(parents=True)
    path.write_text("version https://git-lfs.github.com/spec/v1\n")

    with pytest.raises(ValueError, match="git lfs pull"):
        discover_policies(catalogue_root, "agxcave/Demo-v0")


def test_unsupported_policy_is_reported_instead_of_omitted(catalogue_root: Path) -> None:
    path = catalogue_root / "pretrained/agxcave/Demo-v0/unknown/model.bin"
    path.parent.mkdir(parents=True)
    path.touch()

    with pytest.raises(ValueError, match="framework: unknown"):
        discover_policies(catalogue_root, "agxcave/Demo-v0")


def test_renders_overviews_and_distinguishes_random_actions_from_policies(catalogue_root: Path) -> None:
    tasks = collect_tasks([task_spec()], catalogue_root)
    content = render_catalogue(tasks)

    assert "[Demo-v0](#demo-v0)" in content
    assert "## Demo-v0" in content
    assert "Move a robot toward a target." in content
    assert "No pretrained policy is bundled" in content
    assert "uv run agxcave random-agent agxcave/Demo-v0 --num-episodes 1" in content
    write_sb3_checkpoint(catalogue_root / "pretrained/agxcave/Demo-v0/sb3/final_model.zip", "PPO")
    content = render_catalogue(collect_tasks([task_spec()], catalogue_root))

    assert "### Pretrained policies" in content
    assert "play sb3 agxcave/Demo-v0 pretrained/agxcave/Demo-v0/sb3/final_model.zip --algorithm PPO" in content
    assert "No pretrained policy is bundled" not in content


def test_check_detects_missing_or_stale_output_without_writing(catalogue_root: Path) -> None:
    content = render_catalogue(collect_tasks([task_spec()], catalogue_root))
    target = catalogue_root / CATALOGUE

    assert update_catalogue(catalogue_root, content, check=True) == 1
    assert not target.exists()
    assert update_catalogue(catalogue_root, content) == 0
    assert update_catalogue(catalogue_root, content, check=True) == 0
    target.write_text("old content\n")
    assert update_catalogue(catalogue_root, content, check=True) == 1
    assert target.read_text() == "old content\n"


def test_empty_task_list_is_rejected(catalogue_root: Path) -> None:
    with pytest.raises(ValueError, match="empty catalogue"):
        collect_tasks([], catalogue_root)


def test_check_reports_missing_screenshots_even_when_markdown_is_current(
    catalogue_root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from agxcave import agxtasks
    from scripts import generate_task_catalogue

    content = render_catalogue(collect_tasks([task_spec()], catalogue_root))
    update_catalogue(catalogue_root, content)
    monkeypatch.setattr(generate_task_catalogue, "REPOSITORY", catalogue_root)
    monkeypatch.setattr(agxtasks, "iter_registered_task_specs", lambda: iter([task_spec()]))
    monkeypatch.setattr(sys, "argv", ["generate_task_catalogue.py", "--check"])

    assert generate_task_catalogue.main() == 1
    assert "Missing or failed screenshots: agxcave/Demo-v0" in capsys.readouterr().err
    assert (catalogue_root / CATALOGUE).read_text() == content


def test_existing_screenshot_is_embedded_but_missing_screenshot_is_not_linked(catalogue_root: Path) -> None:
    assert "![Demo-v0 initial scene]" not in render_catalogue(collect_tasks([task_spec()], catalogue_root))
    image = catalogue_root / screenshot_path("agxcave/Demo-v0")
    image.parent.mkdir(parents=True)
    image.touch()

    tasks = collect_tasks([task_spec()], catalogue_root)

    assert tasks[0].screenshot == "screenshots/Demo-v0.png"
    assert "![Demo-v0 initial scene](screenshots/Demo-v0.png)" in render_catalogue(tasks)


def test_capture_reuses_existing_images_and_refresh_replaces_them(
    catalogue_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tasks = collect_tasks([task_spec(), task_spec("agxcave/Demo-v1")], catalogue_root)
    existing = catalogue_root / screenshot_path(tasks[0].id)
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"existing image")
    captured = []

    def run(command: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        captured.append(command[2])
        assert kwargs["cwd"] == catalogue_root
        assert kwargs["timeout"] == 180
        Path(command[3]).write_bytes(b"new image")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", run)

    assert capture_screenshots(tasks, catalogue_root) == []
    assert captured == [tasks[1].id]
    assert existing.read_bytes() == b"existing image"
    assert capture_screenshots(tasks, catalogue_root, refresh=True) == []
    assert captured == [tasks[1].id, tasks[0].id, tasks[1].id]
    assert existing.read_bytes() == b"new image"


@pytest.mark.parametrize("timeout", [False, True])
def test_failed_capture_is_reported_and_other_tasks_continue(
    catalogue_root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], timeout: bool
) -> None:
    tasks = collect_tasks([task_spec(), task_spec("agxcave/Demo-v1")], catalogue_root)
    existing = catalogue_root / screenshot_path(tasks[0].id)
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"existing image")

    def run(command: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        if command[2] == tasks[0].id:
            if timeout:
                raise subprocess.TimeoutExpired(command, 180)
            raise subprocess.CalledProcessError(1, command, output="capture log", stderr="OpenGL unavailable")
        Path(command[3]).write_bytes(b"new image")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", run)

    assert capture_screenshots(tasks, catalogue_root, refresh=True) == [tasks[0].id]
    assert existing.read_bytes() == b"existing image"
    assert (catalogue_root / screenshot_path(tasks[1].id)).is_file()
    assert f"Screenshot failed for {tasks[0].id}" in capsys.readouterr().err


@pytest.mark.skipif(sys.platform == "linux" and not os.environ.get("DISPLAY"), reason="Requires an OpenGL display")
def test_captures_real_task_scene_as_png(tmp_path: Path) -> None:
    output = tmp_path / "franka.png"
    subprocess.run(
        [
            sys.executable,
            str(REPOSITORY / "scripts/capture_task_screenshot.py"),
            "agxcave/Lift-Cube-Franka-v0",
            str(output),
        ],
        cwd=REPOSITORY,
        check=True,
        capture_output=True,
        text=True,
        timeout=90,
    )

    header = output.read_bytes()[:24]
    assert header[:8] == b"\x89PNG\r\n\x1a\n"
    assert struct.unpack(">II", header[16:24]) == (960, 540)


def test_repository_catalogue_covers_registry_and_is_current() -> None:
    from agxcave.agxtasks import iter_registered_task_specs

    specs = list(iter_registered_task_specs())
    tasks = collect_tasks(specs, REPOSITORY)
    with (REPOSITORY / DESCRIPTIONS).open("rb") as file:
        descriptions = tomllib.load(file)["tasks"]

    assert {task.id for task in tasks} == {
        spec.id for spec in specs if spec.kwargs.get("env_cfg_entry_point", "").startswith("agxcave.agxtasks.")
    }
    assert {task.id for task in tasks} == set(descriptions)
    assert all(task.screenshot is not None for task in tasks)
    assert (REPOSITORY / CATALOGUE).read_text(encoding="utf-8") == render_catalogue(tasks)
    assert check_links([REPOSITORY / CATALOGUE]) == []

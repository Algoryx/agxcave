"""Playback and simple agents must work without the optional learning extras."""

import argparse
import subprocess
import sys
from importlib.machinery import PathFinder
from textwrap import dedent

import pytest

from agxcave.cli import optional_dependencies, train_cli
from agxcave.cli.optional_dependencies import require_extra
from agxcave.cli.play import play_lerobot_cli
from agxcave.cli.play_async import play_async_cli

# Top-level packages installed only through the sb3, lerobot or saferl extras.
EXTRA_ONLY_PACKAGES = ["lerobot", "tensorboard", "wandb", "tqdm", "rich", "safe_rl"]


def _hide_modules(monkeypatch: pytest.MonkeyPatch, hidden: set[str]) -> None:
    real_find_spec = optional_dependencies.find_spec

    def find_spec(name: str):
        return None if name in hidden else real_find_spec(name)

    monkeypatch.setattr(optional_dependencies, "find_spec", find_spec)


def test_require_extra_accepts_installed_modules():
    require_extra("sb3", "Training", "numpy", "gymnasium")


def test_require_extra_names_missing_modules_and_install_command(monkeypatch: pytest.MonkeyPatch):
    _hide_modules(monkeypatch, {"tensorboard"})

    with pytest.raises(SystemExit) as error:
        require_extra("sb3", "Training", "numpy", "tensorboard")

    message = str(error.value)
    assert "'sb3' extra" in message
    assert "missing: tensorboard" in message
    assert "uv sync --extra sb3" in message
    assert "numpy" not in message


def test_require_extra_rejects_namespace_only_package(monkeypatch: pytest.MonkeyPatch, tmp_path):
    # A local wandb/ log directory is discoverable even when W&B is not installed.
    (tmp_path / "wandb").mkdir()
    monkeypatch.setattr(optional_dependencies, "find_spec", lambda name: PathFinder.find_spec(name, [str(tmp_path)]))

    with pytest.raises(SystemExit, match="'sb3' extra \\(missing: wandb\\)"):
        require_extra("sb3", "Training", "wandb")


@pytest.mark.parametrize(
    "run",
    [play_lerobot_cli.run, play_async_cli.run_client, play_async_cli.run_server],
)
def test_lerobot_commands_require_lerobot_extra(monkeypatch: pytest.MonkeyPatch, run):
    _hide_modules(monkeypatch, {"lerobot"})

    with pytest.raises(SystemExit, match="'lerobot' extra"):
        run(argparse.Namespace())


@pytest.mark.parametrize("logger", ["tensorboard", "wandb"])
def test_train_requires_selected_logger_from_sb3_extra(monkeypatch: pytest.MonkeyPatch, logger: str):
    _hide_modules(monkeypatch, {logger})

    with pytest.raises(SystemExit, match=f"'sb3' extra \\(missing: {logger}\\)"):
        train_cli.run(argparse.Namespace(logger=logger))


@pytest.mark.parametrize(
    "module",
    [
        "agxcave.cli.play.play_sb3_impl",
        "agxcave.cli.agent_impl",
    ],
)
def test_playback_and_agents_import_without_extras(module: str):
    # Fresh process: other tests may already have imported the extras in this one.
    script = dedent(
        """
        import importlib
        import importlib.abc
        import sys

        hidden = set(sys.argv[2].split(","))

        class HideExtras(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] in hidden:
                    raise ModuleNotFoundError(f"No module named {fullname!r} (hidden by test)", name=fullname)

        sys.meta_path.insert(0, HideExtras())
        importlib.import_module(sys.argv[1])
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script, module, ",".join(EXTRA_ONLY_PACKAGES)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_sb3_wrappers_import_does_not_load_sb3_training_code():
    script = dedent(
        """
        import sys

        import agxcave.agxrl.sb3.wrappers  # noqa: F401

        loaded = sorted(
            name for name in sys.modules
            if name.split(".")[0] == "stable_baselines3"
            or name in {"agxcave.agxrl.sb3.callbacks", "agxcave.agxrl.sb3.envs", "agxcave.agxrl.sb3.vecenv_wrapper"}
        )
        assert not loaded, loaded
        """
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr

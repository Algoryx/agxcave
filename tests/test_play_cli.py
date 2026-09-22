import argparse

import pytest

from agxcave.cli.play.play_cli import configure_parser
from agxcave.agxenvs.utils.parse_cfg import _resolve_entry_point


@pytest.mark.parametrize(
    ("arguments", "command_device"),
    [
        (["agxcave/Task-v0", "run-001"], None),
        (["agxcave/Task-v0", "run-001", "--command-device", "keyboard"], "keyboard"),
    ],
)
def test_play_command_device_is_optional(arguments, command_device):
    args = configure_parser(argparse.ArgumentParser()).parse_args(["sb3", *arguments])

    assert args.command_device == command_device


def test_franka_sb3_config_can_be_loaded_without_saferl():
    config = _resolve_entry_point("agxcave.agxtasks.manipulation.lift.config.franka.agents:sb3_ppo_cfg.yaml")

    assert config["experiment_name"] == "franka_lift"

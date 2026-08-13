import pytest

from agxcave.cli.play_cli import configure_parser


@pytest.mark.parametrize(
    ("arguments", "command_device"),
    [
        (["agxcave/Task-v0", "run-001"], None),
        (["agxcave/Task-v0", "run-001", "--command-device", "keyboard"], "keyboard"),
    ],
)
def test_play_command_device_is_optional(arguments, command_device):
    args = configure_parser().parse_args(arguments)

    assert args.command_device == command_device

import argparse
from collections.abc import Sequence


def add_realtime_arg(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--realtime",
        type=int,
        choices=[0, 1],
        default=None,
        help="Slow down simulation to wallclock time: 1=on, 0=off. Default: Disabled when headless, enabled if not",
    )
    return parser


def resolve_realtime_arg(real_time: int | None, *, headless: bool) -> bool:
    if real_time is None:
        return not headless
    return bool(real_time)


def split_passthrough_args(argv: Sequence[str]) -> tuple[list[str], list[str]]:
    """Split CLI args into parser args and passthrough args after `--`."""
    argv = list(argv)
    if "--" not in argv:
        return argv, []
    separator_index = argv.index("--")
    return argv[:separator_index], argv[separator_index + 1 :]
